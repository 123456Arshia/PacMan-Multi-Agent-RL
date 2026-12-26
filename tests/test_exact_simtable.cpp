// Simultaneous-game capture-time tables (exact/sim_table.hpp) and the oracle built on them
// (exact/oracle_data.hpp): hand maps with known values, a brute force through pm::step, the
// orderings W <= T_p5 <= T_all, the optimal sets, and oracle rollouts in the real simulator.
#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "exact/oracle_data.hpp"
#include "exact/p5.hpp"
#include "exact/sim_table.hpp"
#include "harness.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/startset.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace pm;

namespace {

Maze maze_of(const std::vector<std::pair<int, int>>& free_cells, const std::string& name) {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (auto [r, c] : free_cells)
        g[static_cast<size_t>(r)][static_cast<size_t>(c)] = '.';
    std::string text;
    for (const auto& row : g)
        text += row + "\n";
    return Maze::from_text(text, name);
}

// Cells (1, 1) .. (1, len): a corridor with two dead ends. Cell ids follow the column.
Maze corridor(int len) {
    std::vector<std::pair<int, int>> f;
    for (int c = 1; c <= len; c++)
        f.emplace_back(1, c);
    return maze_of(f, "corridor");
}

// A full rows x cols block of free cells (rows = 2: a ladder; 2 x 2: a 4-cycle).
Maze block(int rows, int cols, const std::string& name) {
    std::vector<std::pair<int, int>> f;
    for (int r = 1; r <= rows; r++)
        for (int c = 1; c <= cols; c++)
            f.emplace_back(r, c);
    return maze_of(f, name);
}

// The 29-cell maze of test_exact_eval.cpp: a ring with a middle link and a dead end.
Maze tiny_maze() {
    std::vector<std::pair<int, int>> f;
    for (int c = 1; c <= 8; c++) {
        f.emplace_back(1, c);
        f.emplace_back(6, c);
    }
    for (int r = 2; r <= 5; r++) {
        f.emplace_back(r, 1);
        f.emplace_back(r, 8);
        f.emplace_back(r, 5);
    }
    f.emplace_back(7, 3);
    return maze_of(f, "tiny");
}

Maze wrap_cross() {
    std::vector<std::pair<int, int>> f;
    for (int c = 0; c < Maze::kCols; c++)
        f.emplace_back(3, c);
    for (int r = 0; r < Maze::kRows; r++)
        f.emplace_back(r, 5);
    return maze_of(f, "wrap_cross");
}

State st(int p, int a, int b) {
    State s;
    s.k = 2;
    s.pac = p;
    s.ghost[0] = a;
    s.ghost[1] = b;
    return s;
}

constexpr int kInf = 1 << 20;

// Reference: Jacobi iteration of the definition through the simulator's own step().
// options(s) is the evader's option mask.
std::vector<int> brute_force(const Maze& m, const std::function<uint8_t(const State&)>& options) {
    const int n = m.n();
    const size_t N = static_cast<size_t>(n) * n * n;
    auto idx = [&](int p, int a, int b) { return (static_cast<size_t>(p) * n + a) * n + b; };
    std::vector<int> v(N, kInf), nv(N);
    for (int p = 0; p < n; p++)
        for (int a = 0; a < n; a++)
            for (int b = 0; b < n; b++)
                if (p == a || p == b) v[idx(p, a, b)] = 0;
    bool changed = true;
    while (changed) {
        changed = false;
        for (int p = 0; p < n; p++)
            for (int a = 0; a < n; a++)
                for (int b = 0; b < n; b++) {
                    const size_t i = idx(p, a, b);
                    nv[i] = v[i];
                    if (p == a || p == b) continue;
                    const State s = st(p, a, b);
                    const uint8_t opts = options(s);
                    int best = kInf;
                    for (int j = 0; j < 16; j++) {
                        const int ga[2] = {j & 3, j >> 2};
                        if (m.neighbor(a, ga[0]) < 0 || m.neighbor(b, ga[1]) < 0) continue;
                        int worst = 0;
                        for (int d = 0; d < 5; d++) {
                            if (!(opts >> d & 1)) continue;
                            const StepResult r = step(m, s, d, ga, 1000000);
                            const int x = r.captured
                                              ? 0
                                              : v[idx(r.next.pac, r.next.ghost[0], r.next.ghost[1])];
                            worst = std::max(worst, x);
                        }
                        best = std::min(best, worst);
                    }
                    const int val = best >= kInf ? kInf : best + 1;
                    if (val != v[i]) {
                        nv[i] = val;
                        changed = true;
                    }
                }
        v.swap(nv);
    }
    return v;
}

int value(const SimTable& t, int p, int a, int b) {
    const uint16_t x = t.at(p, a, b);
    return x == SimTable::kNotForced ? kInf : x;
}

void check_against_brute_force(const Maze& m) {
    const int n = m.n();
    // Any evader.
    const SimTable ta = SimTable::build(m, EvaderSet::All, nullptr, 2);
    const std::vector<int> ra = brute_force(m, [&](const State& s) { return pac_legal(m, s.pac); });
    // P5's support.
    const ForcedTable w = ForcedTable::build(m, 2);
    const std::vector<uint8_t> sup = p5_support_table(m, w, 2);
    const SimTable tp = SimTable::build(m, EvaderSet::P5, &sup, 2);
    const std::vector<int> rp = brute_force(m, [&](const State& s) { return p5_support(m, w, s); });
    long bad_a = 0, bad_p = 0, bad_order = 0, bad_set = 0;
    for (int p = 0; p < n; p++)
        for (int a = 0; a < n; a++)
            for (int b = 0; b < n; b++) {
                const size_t i = (static_cast<size_t>(p) * n + a) * n + b;
                const int va = value(ta, p, a, b), vp = value(tp, p, a, b);
                bad_a += va != ra[i];
                bad_p += vp != rp[i];
                const int wv = w.at(p, a, b) == ForcedTable::kNotForced ? kInf : w.at(p, a, b);
                bad_order += !(wv <= vp && vp <= va);
                if (p == a || p == b) continue;
                // A* is non-empty exactly when T is finite, and each of its actions attains T - 1.
                const State s = st(p, a, b);
                const JointEval ea = sim_joint_eval(m, ta, s, pac_legal(m, p));
                const JointEval ep = sim_joint_eval(m, tp, s, sup[i]);
                bad_set += (ea.optimal != 0) != (va < kInf);
                bad_set += (ep.optimal != 0) != (vp < kInf);
                bad_set += (ea.optimal & ~ea.legal) != 0;
                for (int j = 0; j < 16; j++) {
                    if (!(ea.legal >> j & 1)) continue;
                    if (va < kInf) bad_set += ((ea.optimal >> j & 1) != 0) != (ea.worst[j] == va - 1);
                    if (va < kInf) bad_set += ea.worst[j] < va - 1; // nothing beats the optimum
                }
            }
    CHECK_EQ(bad_a, 0L);
    CHECK_EQ(bad_p, 0L);
    CHECK_EQ(bad_order, 0L);
    CHECK_EQ(bad_set, 0L);
}

std::string repo(const std::string& rel) {
    return pm::test::data_path(rel);
}

} // namespace

PM_TEST(simtable_corridor_known_values) {
    // Cells 0..4 in a row. Ghosts cannot pass each other's side: the evader is cornered.
    const Maze m = corridor(5);
    REQUIRE(m.n() == 5);
    const SimTable t = SimTable::build(m, EvaderSet::All, nullptr, 1);
    // Pac-Man in the dead end, both ghosts at the far end: the ghost walks 4 steps; on the last
    // one STAY is a same-cell capture and stepping out is a swap.
    CHECK_EQ(value(t, 0, 4, 4), 4);
    CHECK_EQ(value(t, 0, 1, 4), 1);
    // Sandwiched in the middle: two steps (after one step both ghosts are adjacent).
    CHECK_EQ(value(t, 2, 0, 4), 2);
    // Both ghosts on one side: Pac-Man retreats to the dead end at distance 2 + 2.
    CHECK_EQ(value(t, 2, 4, 4), 4);
    CHECK_EQ(value(t, 2, 3, 4), 3);
    // Terminal states.
    CHECK_EQ(value(t, 3, 3, 0), 0);
    // Symmetric in the ghosts.
    for (int p = 0; p < 5; p++)
        for (int a = 0; a < 5; a++)
            for (int b = 0; b < 5; b++)
                CHECK_EQ(t.at(p, a, b), t.at(p, b, a));
    // A* at (2; 0, 4): both ghosts must step towards Pac-Man: ghost 0 RIGHT, ghost 1 LEFT.
    const JointEval e = sim_joint_eval(m, t, st(2, 0, 4), pac_legal(m, 2));
    CHECK_EQ(int(e.optimal), 1 << (RIGHT + 4 * LEFT));
    CHECK_EQ(e.T, 2);
}

PM_TEST(simtable_cycle_two_ghosts_force_by_splitting) {
    // A simple 4-cycle: the ghosts go round both ways, so capture IS forced (T = 2 from the
    // opposite corner).
    const Maze m = block(2, 2, "ring4");
    REQUIRE(m.n() == 4);
    const SimTable t = SimTable::build(m, EvaderSet::All, nullptr, 1);
    const int p = m.cell_of(1, 1), far = m.cell_of(2, 2);
    CHECK_EQ(value(t, p, far, far), 2);
    for (int a = 0; a < 4; a++)
        for (int b = 0; b < 4; b++)
            CHECK(value(t, p, a, b) < kInf);
}

PM_TEST(simtable_open_block_not_forced_against_any_evader) {
    // A 3 x 4 open block has enough cycles that two ghosts that cannot see the evader's move
    // cannot force capture from most states: T_all = infinity there and A* is empty, while the
    // order-(b) table W (ghosts see the move) is forced everywhere. The exact pattern is checked
    // against the brute force.
    const Maze m = block(3, 4, "block34");
    const SimTable t = SimTable::build(m, EvaderSet::All, nullptr, 1);
    const ForcedTable w = ForcedTable::build(m, 1);
    const std::vector<int> ref =
        brute_force(m, [&](const State& s) { return pac_legal(m, s.pac); });
    const int n = m.n();
    long inf = 0, nonterm = 0, w_inf = 0, mism = 0, nonempty = 0;
    for (int p = 0; p < n; p++)
        for (int a = 0; a < n; a++)
            for (int b = 0; b < n; b++) {
                if (p == a || p == b) continue;
                nonterm++;
                const int v = value(t, p, a, b);
                mism += v != ref[(static_cast<size_t>(p) * n + a) * n + b];
                w_inf += w.at(p, a, b) == ForcedTable::kNotForced;
                if (v < kInf) continue;
                inf++;
                nonempty += sim_joint_eval(m, t, st(p, a, b), pac_legal(m, p)).optimal != 0;
            }
    std::fprintf(stderr, "  block 3x4: %ld of %ld non-terminal states not forced (T_all)\n", inf,
                 nonterm);
    CHECK_EQ(mism, 0L);
    CHECK(inf > 0);
    CHECK_EQ(nonempty, 0L);
    CHECK_EQ(w_inf, 0L);
}

PM_TEST(simtable_matches_brute_force_on_small_maps) {
    check_against_brute_force(corridor(6));
    check_against_brute_force(block(2, 2, "ring4"));
    check_against_brute_force(block(2, 4, "ladder"));
    check_against_brute_force(block(3, 3, "room33"));
    check_against_brute_force(tiny_maze());
    // A borderless map: a full row (horizontal wrap ring of 29 cells) crossed by a full column
    // (vertical wrap ring of 20 cells), 48 cells; moves and swap captures across both wrap edges.
    const Maze wr = wrap_cross();
    CHECK(wr.wraps_horizontal());
    CHECK(wr.wraps_vertical());
    CHECK_EQ(wr.n(), 48);
    check_against_brute_force(wr);
}

PM_TEST(simtable_thread_count_and_cache_roundtrip) {
    const Maze m = tiny_maze();
    const SimTable t1 = SimTable::build(m, EvaderSet::All, nullptr, 1);
    const SimTable t4 = SimTable::build(m, EvaderSet::All, nullptr, 4);
    CHECK(t1.data() == t4.data());
    CHECK_EQ(t1.sweeps(), t4.sweeps());
    const std::string dir =
        (std::filesystem::temp_directory_path() / "pm_simtable_test").string();
    std::filesystem::remove_all(dir);
    bool built = false;
    const SimTable a = load_or_build_sim_table(m, EvaderSet::All, dir, nullptr, 1, &built);
    CHECK(built);
    const SimTable b = load_or_build_sim_table(m, EvaderSet::All, dir, nullptr, 1, &built);
    CHECK(!built);
    CHECK(a.data() == b.data());
    CHECK(a.data() == t1.data());
    CHECK_EQ(b.sweeps(), t1.sweeps());
    // A cache file is refused for another map or evader set.
    const std::string path = sim_table_cache_path(dir, m, EvaderSet::All);
    bool threw = false;
    try {
        SimTable::load(path, corridor(5), EvaderSet::All);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        SimTable::load(path, m, EvaderSet::P5);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    // P5 tables need W to build.
    threw = false;
    try {
        load_or_build_sim_table(m, EvaderSet::P5, dir, nullptr, 1);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    std::filesystem::remove_all(dir);
}

namespace {

struct MapTables {
    Maze m;
    std::shared_ptr<const ForcedTable> w;
    SimTable all, p5;
    explicit MapTables(const std::string& rel)
        : m(Maze::load(repo(rel))),
          w(std::make_shared<ForcedTable>(ForcedTable::build(m, 4))) {
        all = SimTable::build(m, EvaderSet::All, nullptr, 4);
        const std::vector<uint8_t> sup = p5_support_table(m, *w, 4);
        p5 = SimTable::build(m, EvaderSet::P5, &sup, 4);
    }
};

// Oracle rollouts from protocol-R starts: capture within T(start), T strictly decreasing along
// the way. Returns the number of forced starts tested.
int rollout_check(const Maze& m, const OracleContext& c, const std::string& evader, int starts,
                  uint64_t seed) {
    auto pac = make_pacman(evader, m, c.w);
    int tested = 0;
    long late = 0, uncaught = 0, left = 0, not_decreasing = 0;
    for (int i = 0; i < starts; i++) {
        Stream ss(stream_key("test-simtable-start", seed, static_cast<uint64_t>(i)));
        const State s0 = sample_start(m, 2, ss);
        if (c.t.at(s0) == SimTable::kNotForced) continue;
        tested++;
        Stream env(stream_key("test-simtable-env", seed, static_cast<uint64_t>(i)));
        std::vector<State> visited;
        const RolloutResult r = oracle_rollout(c, *pac, s0, 1000, env, &visited);
        uncaught += !r.captured;
        late += r.T > c.t.at(s0);
        left += r.left_forced;
        for (size_t j = 1; j < visited.size(); j++)
            not_decreasing += c.t.at(visited[j]) >= c.t.at(visited[j - 1]);
    }
    CHECK_EQ(uncaught, 0L);
    CHECK_EQ(late, 0L);
    CHECK_EQ(left, 0L);
    CHECK_EQ(not_decreasing, 0L);
    return tested;
}

} // namespace

PM_TEST(simtable_orderings_and_oracle_rollouts_loops_a) {
    const MapTables x("maps/loops_a.txt");
    const TableCompare cw = compare_tables(x.m, x.w->data(), x.p5.data());
    const TableCompare ca = compare_tables(x.m, x.p5.data(), x.all.data());
    CHECK_EQ(cw.violations, 0LL); // W <= T_p5
    CHECK_EQ(ca.violations, 0LL); // T_p5 <= T_all
    CHECK_EQ(cw.prot_lo_forced, cw.prot); // loops_a: W forced from every protocol-R start
    CHECK_EQ(cw.prot_hi_forced, cw.prot); // ... and so are T_p5
    CHECK_EQ(ca.prot_hi_forced, ca.prot); // ... and T_all
    CHECK(cw.prot_equal < cw.prot);       // but the simultaneous game is slower on some starts
    // A*_p5 against the real P5: capture within T_p5(start).
    const OracleContext cp{x.m, x.p5, x.w};
    CHECK(rollout_check(x.m, cp, "P5", 300, 1) == 300);
    // A*_all against P5, P3, P1 (the uniformly random evader) and a half-random P5.
    const OracleContext call{x.m, x.all, x.w};
    for (const char* ev : {"P5", "P3", "P1", "P5eta:0.5"})
        CHECK(rollout_check(x.m, call, ev, 200, 2) == 200);
}

PM_TEST(simtable_orderings_and_oracle_rollouts_borderless_rooms) {
    // A borderless training map where T_p5 is forced everywhere but T_all on few starts.
    const MapTables x("maps/e3/train/rooms_nb_s1003.txt");
    const TableCompare cw = compare_tables(x.m, x.w->data(), x.p5.data());
    const TableCompare ca = compare_tables(x.m, x.p5.data(), x.all.data());
    CHECK_EQ(cw.violations, 0LL);
    CHECK_EQ(ca.violations, 0LL);
    CHECK_EQ(cw.prot_hi_forced, cw.prot);
    CHECK(ca.prot_hi_forced < ca.prot / 2);
    const OracleContext cp{x.m, x.p5, x.w};
    CHECK(rollout_check(x.m, cp, "P5", 300, 3) == 300);
    const OracleContext call{x.m, x.all, x.w};
    int tested = 0;
    for (const char* ev : {"P5", "P3", "P1"})
        tested += rollout_check(x.m, call, ev, 2000, 4);
    CHECK(tested > 100);
    // The stats agree with the comparison's counts.
    const std::vector<uint8_t> sup = p5_support_table(x.m, *x.w, 4);
    const SimTableStats s5 = sim_table_stats(x.m, x.p5, &sup, 4);
    CHECK_EQ(s5.prot, cw.prot);
    CHECK_EQ(s5.prot_forced, cw.prot_hi_forced);
    CHECK(s5.all_mean_optimal >= 1.0);
    CHECK(s5.all_mean_optimal <= s5.all_mean_legal);
}

PM_TEST(oracle_dataset_properties) {
    const MapTables x("maps/loops_a.txt");
    const OracleContext c{x.m, x.p5, x.w};
    OracleDataConfig cfg;
    cfg.traj_states = 700;
    cfg.unif_states = 500;
    cfg.holdout_every = 5;
    cfg.seed = 7;
    const StartSet excl = StartSet::load(repo("maps/e3/starts/loops_a_test.txt"), x.m);
    const OracleDataset d = generate_oracle_dataset(c, cfg, {excl});
    const OracleDataset d2 = generate_oracle_dataset(c, cfg, {excl});
    REQUIRE(d.samples.size() == d2.samples.size());
    long diff = 0;
    for (size_t i = 0; i < d.samples.size(); i++)
        diff += std::memcmp(&d.samples[i], &d2.samples[i], sizeof(OracleSample)) != 0;
    CHECK_EQ(diff, 0L); // deterministic
    CHECK_EQ(d.traj_left_forced, 0LL);
    CHECK_EQ(d.traj_timeouts, 0LL);
    CHECK_EQ(static_cast<long>(d.samples.size()), 1200L); // nothing is dropped
    std::set<std::array<int, 3>> trained, held, seen;
    long traj = 0, unif = 0, bad = 0, nheld = 0, nseen = 0, flag_bad = 0;
    std::set<int> times;
    for (const OracleSample& o : d.samples) {
        (o.kind == 0 ? traj : unif)++;
        nheld += o.heldout == kHeldout;
        nseen += o.heldout == kHeldoutSeen;
        flag_bad += o.heldout > kHeldoutSeen;
        const std::array<int, 3> key{o.p, std::min(o.g0, o.g1), std::max(o.g0, o.g1)};
        (o.heldout == 0 ? trained : o.heldout == kHeldout ? held : seen).insert(key);
        const State s = st(o.p, o.g0, o.g1);
        const JointEval e = c.eval(s);
        bad += e.T != o.T || e.optimal != o.optimal || e.legal != o.legal || o.optimal == 0;
        bad += o.t >= cfg.H;
        times.insert(o.t);
        for (int j = 0; j < 16; j++) {
            const bool legal = (o.legal >> j) & 1, opt = (o.optimal >> j) & 1;
            bad += legal != (o.regret[j] != kRegretIllegal);
            bad += opt != (o.regret[j] == 0);
        }
    }
    CHECK_EQ(bad, 0L);
    CHECK(traj > 600);
    CHECK(unif > 450);
    CHECK(nheld > 100);
    CHECK(times.size() > 50); // t is spread over [0, H)
    CHECK_EQ(flag_bad, 0L);
    CHECK_EQ(nseen, static_cast<long>(d.heldout_seen));
    long strict_bad = 0, seen_bad = 0;
    for (const auto& k : held)
        strict_bad += trained.count(k) != 0; // held-out positions are never trained on
    for (const auto& k : seen)
        seen_bad += trained.count(k) == 0; // "seen" = exactly the held-out draws that are
    CHECK_EQ(strict_bad, 0L);
    CHECK_EQ(seen_bad, 0L);
    // A denser set has held-out draws on trained positions: they are marked, not dropped.
    {
        OracleDataConfig cd = cfg;
        cd.traj_states = 6000;
        cd.unif_states = 0;
        cd.holdout_every = 2;
        const OracleDataset dd = generate_oracle_dataset(c, cd, {excl});
        CHECK_EQ(static_cast<long>(dd.samples.size()), 6000L);
        std::set<std::array<int, 3>> tr;
        for (const OracleSample& o : dd.samples)
            if (!o.heldout) tr.insert({o.p, std::min(o.g0, o.g1), std::max(o.g0, o.g1)});
        long wrong = 0, marked = 0;
        for (const OracleSample& o : dd.samples) {
            if (!o.heldout) continue;
            const bool in = tr.count({o.p, std::min(o.g0, o.g1), std::max(o.g0, o.g1)}) != 0;
            wrong += in != (o.heldout == kHeldoutSeen);
            marked += o.heldout == kHeldoutSeen;
        }
        CHECK_EQ(wrong, 0L);
        CHECK(marked > 0);
        CHECK_EQ(marked, static_cast<long>(dd.heldout_seen));
    }
    // Marking does not depend on the holdout: the same draws with nothing held out.
    {
        OracleDataConfig c0 = cfg;
        c0.holdout_every = 0;
        const OracleDataset all = generate_oracle_dataset(c, c0, {excl});
        REQUIRE(all.samples.size() == d.samples.size());
        long differ = 0;
        for (size_t i = 0; i < d.samples.size(); i++)
            differ += all.samples[i].p != d.samples[i].p || all.samples[i].g0 != d.samples[i].g0 ||
                      all.samples[i].g1 != d.samples[i].g1 || all.samples[i].t != d.samples[i].t;
        CHECK_EQ(differ, 0L);
    }
    // Excluded starts are redrawn: excluding the first trajectory's start changes it.
    {
        OracleDataConfig c1 = cfg;
        c1.traj_states = 50;
        c1.unif_states = 0;
        const OracleDataset a = generate_oracle_dataset(c, c1, {});
        REQUIRE(!a.samples.empty());
        StartSet one;
        one.map_name = x.m.name();
        one.map_sha256 = x.m.file_sha256();
        one.k = 2;
        one.ids.push_back(0);
        one.starts.push_back(st(a.samples[0].p, a.samples[0].g1, a.samples[0].g0)); // twin
        const OracleDataset b = generate_oracle_dataset(c, c1, {one});
        REQUIRE(!b.samples.empty());
        CHECK(a.samples[0].p != b.samples[0].p || a.samples[0].g0 != b.samples[0].g0 ||
              a.samples[0].g1 != b.samples[0].g1);
    }
    // Save / load round trip.
    const std::string path =
        (std::filesystem::temp_directory_path() / "pm_oracle_ds_test.imitds").string();
    d.save(path);
    const OracleDataset back = OracleDataset::load(path);
    CHECK_EQ(back.map_sha256, d.map_sha256);
    CHECK(back.labels == EvaderSet::P5);
    CHECK_EQ(back.traj_starts, d.traj_starts);
    CHECK_EQ(back.heldout_seen, d.heldout_seen);
    REQUIRE(back.samples.size() == d.samples.size());
    CHECK(std::memcmp(back.samples.data(), d.samples.data(),
                      d.samples.size() * sizeof(OracleSample)) == 0);
    std::filesystem::remove(path);
    // holdout_every = 1: everything is held out; 0: nothing.
    cfg.holdout_every = 1;
    cfg.traj_states = 100;
    cfg.unif_states = 100;
    for (const OracleSample& o : generate_oracle_dataset(c, cfg, {}).samples)
        CHECK(o.heldout == 1);
    cfg.holdout_every = 0;
    for (const OracleSample& o : generate_oracle_dataset(c, cfg, {}).samples)
        CHECK(o.heldout == 0);
}
