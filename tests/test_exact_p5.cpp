// Forced-time table, golden files and P5 / P5-eta against the research reference.
#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "exact/p5.hpp"
#include "harness.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"
#include "sim/sha256.hpp"
#include "test_exact_research.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

#include <unistd.h>

using namespace pm;
using pm::test::data_path;

namespace {

Maze load_map(const std::string& name) {
    return Maze::load(data_path("maps/" + name + ".txt"));
}

std::shared_ptr<const ForcedTable> loops_a_table() {
    static const Maze m = load_map("loops_a");
    static const auto t = std::make_shared<const ForcedTable>(ForcedTable::build(m, 4));
    return t;
}

std::filesystem::path scratch_dir() {
    auto d =
        std::filesystem::temp_directory_path() / ("pm_test_exact_" + std::to_string(::getpid()));
    std::filesystem::create_directories(d);
    return d;
}

// The Table D row (stage0/rgame_b_k2.csv) of a map, checked against built statistics.
void check_table_d(const ForcedTable& t, const std::string& map) {
    const auto csv = test::read_csv(test::stage0_path("rgame_b_k2.csv"));
    const auto rows = csv.select({map});
    REQUIRE(rows.size() == 1);
    const auto& r = *rows[0];
    const ForcedTableStats& s = t.stats();
    CHECK_EQ(t.n(), static_cast<int>(csv.num(r, "n")));
    CHECK_EQ(t.sweeps(), static_cast<int>(csv.num(r, "sweeps")));
    CHECK_EQ(s.valid_ordered, static_cast<long long>(csv.num(r, "prot_valid_ordered")));
    CHECK_NEAR(static_cast<double>(s.forced) / s.valid_ordered, csv.num(r, "prot_frac_forced"),
               5e-7);
    CHECK_NEAR(s.mean_T, csv.num(r, "prot_mean_T"), 5.0001e-4);
    CHECK_EQ(s.median_T, static_cast<int>(csv.num(r, "prot_median_T")));
    CHECK_EQ(s.p90_T, static_cast<int>(csv.num(r, "prot_p90_T")));
    CHECK_EQ(s.max_T, static_cast<int>(csv.num(r, "prot_max_T")));
}

} // namespace

PM_TEST(exact_table_matches_research_table_loops_a) {
    const Maze m = load_map("loops_a");
    const ref::Map rm = ref::load(data_path("maps/"), "loops_a");
    const test::IdMap ids(m, rm);
    const ref::Win W = ref::compute_win_b(rm);
    const auto t = loops_a_table();
    REQUIRE(rm.n == m.n());
    CHECK_EQ(t->sweeps(), W.sweeps);
    long bad = 0, notforced = 0, asym = 0;
    for (int p = 0; p < m.n(); p++)
        for (int a = 0; a < m.n(); a++)
            for (int b = 0; b < m.n(); b++) {
                const uint16_t v = t->at(p, a, b);
                const int rv = W.at(ids.to_ref[p], ids.to_ref[a], ids.to_ref[b]);
                if (v == ForcedTable::kNotForced) notforced++;
                const int vv = v == ForcedTable::kNotForced ? 0 : v; // research: 0 = not forced
                bad += vv != rv;
                asym += v != t->at(p, b, a);
                if ((p == a || p == b) && v != ForcedTable::kTerminal) bad++;
            }
    CHECK_EQ(bad, 0L);
    CHECK_EQ(asym, 0L);
    CHECK_EQ(notforced, 0L); // two ghosts force capture from every state of loops_a
}

PM_TEST(exact_p5_matches_research_p5_act_loops_a) {
    const Maze m = load_map("loops_a");
    const ref::Map rm = ref::load(data_path("maps/"), "loops_a");
    const test::IdMap ids(m, rm);
    const ref::Win W = ref::compute_win_b(rm);
    const auto t = loops_a_table();
    P5Policy p5(t);
    Stream gen(stream_key("test-exact-p5-states", 0, 0));
    long mask_bad = 0, act_bad = 0, time_bad = 0, draw_bad = 0, ties = 0;
    const int kStates = 20000;
    for (int it = 0; it < kStates; it++) {
        State s;
        s.k = 2;
        do {
            s.pac = static_cast<int>(gen.uniform(m.n()));
            s.ghost[0] = static_cast<int>(gen.uniform(m.n()));
            s.ghost[1] = static_cast<int>(gen.uniform(m.n()));
            // A third of the states put ghost 0 next to Pac-Man (close-range play).
            if (it % 3 == 0) {
                const uint8_t gl = ghost_legal(m, s.pac);
                int dirs[4], nd = 0;
                for (int d = 0; d < 4; d++)
                    if (gl >> d & 1) dirs[nd++] = d;
                s.ghost[0] = m.neighbor(s.pac, dirs[gen.uniform(nd)]);
            }
        } while (s.pac == s.ghost[0] || s.pac == s.ghost[1]);
        const int rp = ids.to_ref[s.pac];
        const int rg[2] = {ids.to_ref[s.ghost[0]], ids.to_ref[s.ghost[1]]};
        // Option values.
        for (int i = 0; i < static_cast<int>(rm.po[rp].size()); i++) {
            const int dir = test::ref_option_dir(rm, rp, i);
            const int o = m.neighbor(s.pac, dir);
            const int T = p5_option_time(m, *t, s.pac, s.ghost[0], s.ghost[1], o);
            const int rT = ref::p5_T(rm, W, rp, rg, rm.po[rp][i]);
            time_bad += T != rT;
            time_bad += p5_option_key(m, *t, s.pac, s.ghost[0], s.ghost[1], o) !=
                        ref::p5_key(rm, W, rp, rg, rm.po[rp][i]);
        }
        // Argmax set.
        const uint8_t mk = p5_support(m, *t, s);
        const uint8_t rmk = test::ref_mask_to_dirs(rm, rp, ref::p5_mask(rm, W, rp, rg));
        mask_bad += mk != rmk;
        ties += __builtin_popcount(mk) > 1;
        // Decision with identical random streams, draw for draw.
        Stream a(stream_key("test-exact-p5-ties", 0, it)),
            b(stream_key("test-exact-p5-ties", 0, it));
        const int dir = p5.act(m, s, a);
        const int rc = ref::p5_act_stream(rm, W, rp, rg, b);
        act_bad += ids.to_pm[rc] != m.neighbor(s.pac, dir);
        draw_bad += a.state() != b.state();
    }
    CHECK_EQ(time_bad, 0L);
    CHECK_EQ(mask_bad, 0L);
    CHECK_EQ(act_bad, 0L);
    CHECK_EQ(draw_bad, 0L);
    CHECK(ties > 100); // the tie-breaking path is exercised
    std::fprintf(stderr, "  %d states, %ld with ties\n", kStates, ties);
}

PM_TEST(exact_table_hash_independent_of_threads) {
    const Maze m = load_map("loops_a");
    const ForcedTable t1 = ForcedTable::build(m, 1);
    const ForcedTable t4 = ForcedTable::build(m, 4);
    CHECK_EQ(t1.hash(), t4.hash());
    CHECK(t1.data() == t4.data());
    CHECK_EQ(t1.sweeps(), t4.sweeps());
    CHECK_EQ(t1.hash(), forced_table_hash(m.file_sha256(), m.n(), t1.data()));
    CHECK_EQ(t1.hash().size(), size_t(64));
}

PM_TEST(exact_golden_loops_a_matches_table_d) {
    const Maze m = load_map("loops_a");
    const std::string golden = forced_table_golden_path(data_path("configs"), m);
    const auto t = load_or_build_forced_table(m, golden, false);
    check_table_d(*t, "loops_a");
    CHECK_EQ(t->hash(), loops_a_table()->hash());
    CHECK(check_forced_table_golden(m, *t, golden).empty());
}

PM_TEST(exact_golden_missing_and_mismatch) {
    const Maze m = load_map("loops_a");
    const auto dir = scratch_dir();
    const std::string path = (dir / "p5_loops_a.txt").string();
    std::filesystem::remove(path);
    bool threw = false;
    try {
        load_or_build_forced_table(m, path, false);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    const auto t = load_or_build_forced_table(m, path, true); // writes it
    CHECK(std::filesystem::exists(path));
    CHECK(check_forced_table_golden(m, *t, path).empty());
    CHECK_EQ(read_file(path), read_file(data_path("configs/p5_loops_a.txt")));
    // A changed value is detected.
    std::string text = read_file(path);
    const size_t pos = text.find("sweeps=55");
    REQUIRE(pos != std::string::npos);
    text.replace(pos, 9, "sweeps=54");
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f << text;
    }
    threw = false;
    try {
        load_or_build_forced_table(m, path, true);
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("sweeps") != std::string::npos;
    }
    CHECK(threw);
    std::filesystem::remove_all(dir);
}

PM_TEST(exact_p5_eta_behaviour) {
    const Maze m = load_map("loops_a");
    const auto t = loops_a_table();
    P5Policy p5(t), p5e0(t, 0.0), p5e1(t, 1.0), p5e(t, 0.25);
    CHECK_EQ(p5.name(), std::string("P5"));
    CHECK_EQ(p5e.name(), std::string("P5eta:0.25"));
    Stream gen(stream_key("test-exact-p5-eta", 0, 0));
    long same0 = 0, deviate = 0, n = 0;
    std::array<long, 5> hist1{};
    State s;
    s.k = 2;
    // A fixed state where P5 has a unique choice.
    for (int tries = 0;; tries++) {
        REQUIRE(tries < 10000);
        s.pac = static_cast<int>(gen.uniform(m.n()));
        s.ghost[0] = static_cast<int>(gen.uniform(m.n()));
        s.ghost[1] = static_cast<int>(gen.uniform(m.n()));
        if (s.pac == s.ghost[0] || s.pac == s.ghost[1]) continue;
        if (__builtin_popcount(p5_support(m, *t, s)) == 1 &&
            __builtin_popcount(pac_legal(m, s.pac)) >= 3)
            break;
    }
    const int best = __builtin_ctz(p5_support(m, *t, s));
    const uint8_t legal = pac_legal(m, s.pac);
    for (int i = 0; i < 20000; i++) {
        Stream a(stream_key("x", 1, i)), b(stream_key("x", 1, i)), c(stream_key("x", 2, i)),
            d(stream_key("x", 3, i));
        // eta = 0 is exactly P5, with the same draws.
        same0 += p5.act(m, s, a) == p5e0.act(m, s, b) && a.state() == b.state();
        const int x = p5e1.act(m, s, c);
        CHECK(legal >> x & 1);
        hist1[x]++;
        deviate += p5e.act(m, s, d) != best;
        n++;
    }
    CHECK_EQ(same0, n);
    const int nl = __builtin_popcount(legal);
    for (int dir = 0; dir < 5; dir++)
        if (legal >> dir & 1) CHECK_NEAR(hist1[dir] / static_cast<double>(n), 1.0 / nl, 0.02);
    // P(deviate) = eta * (nl - 1) / nl.
    CHECK_NEAR(deviate / static_cast<double>(n), 0.25 * (nl - 1) / nl, 0.015);
}

PM_TEST(exact_make_pacman_factory) {
    const Maze m = load_map("loops_a");
    const std::string golden_dir = data_path("configs");
    CHECK_EQ(make_pacman("P1", m, golden_dir)->name(), std::string("P1"));
    CHECK_EQ(make_pacman("P2", m, golden_dir)->name(), std::string("P2"));
    CHECK_EQ(make_pacman("P3", m, golden_dir)->name(), std::string("P3"));
    CHECK_EQ(make_pacman("P5", m, golden_dir)->name(), std::string("P5"));
    CHECK_EQ(make_pacman("P5eta:0.1", m, golden_dir)->name(), std::string("P5eta:0.1"));
    CHECK_EQ(make_pacman("P5eta:0.1", m, loops_a_table())->name(), std::string("P5eta:0.1"));
    for (const char* bad : {"P4", "P5eta:", "P5eta:2", "P5eta:x", "p5"}) {
        bool threw = false;
        try {
            make_pacman(bad, m, golden_dir);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    // A table for another map is refused.
    const Maze other = load_map("loops_b");
    bool threw = false;
    try {
        make_pacman("P5", other, loops_a_table());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    // The scripted policies P1-P3 are the pm_sim ones (same choices, same draws).
    auto mine = make_pacman("P3", m, golden_dir);
    auto sim = make_scripted_pacman("P3");
    Stream gen(stream_key("test-exact-factory", 0, 0));
    for (int i = 0; i < 2000; i++) {
        State s;
        s.k = 2;
        s.pac = static_cast<int>(gen.uniform(m.n()));
        s.ghost[0] = static_cast<int>(gen.uniform(m.n()));
        s.ghost[1] = static_cast<int>(gen.uniform(m.n()));
        Stream a(stream_key("y", 0, i)), b(stream_key("y", 0, i));
        CHECK_EQ(mine->act(m, s, a), sim->act(m, s, b));
    }
}

// The min-dist secondary key applies only between unforced options (T == kP5Inf), as in the
// research p5_key; ties at a finite T stay ties (uniform) even when the options' distances to the
// ghosts differ. (An implementation that broke every tie by min-dist would fail this.)
PM_TEST(exact_p5_distance_breaks_only_unforced_ties) {
    const Maze m = load_map("loops_a");
    const auto t = loops_a_table();
    long finite_ties = 0, finite_ties_unequal_dist = 0, bad = 0;
    State s;
    s.k = 2;
    for (int p = 0; p < m.n(); p++)
        for (int a = 0; a < m.n(); a++)
            for (int b = a + 1; b < m.n(); b += 7) {
                if (p == a || p == b) continue;
                s.pac = p;
                s.ghost[0] = a;
                s.ghost[1] = b;
                const uint8_t mk = p5_support(m, *t, s);
                if (__builtin_popcount(mk) < 2) continue;
                int T0 = -1, dmin = 1 << 30, dmax = -1;
                for (int dir = 0; dir < 5; dir++) {
                    if (!(mk >> dir & 1)) continue;
                    const int o = m.neighbor(p, dir);
                    const int T = p5_option_time(m, *t, p, a, b, o);
                    if (T0 < 0) T0 = T;
                    bad += T != T0; // every supported option has the same T
                    const int d = std::min(m.dist(o, a), m.dist(o, b));
                    dmin = std::min(dmin, d);
                    dmax = std::max(dmax, d);
                }
                if (T0 == kP5Inf) {
                    bad += dmin != dmax; // unforced ties: equal min-dist
                } else {
                    finite_ties++;
                    finite_ties_unequal_dist += dmin != dmax;
                }
            }
    CHECK_EQ(bad, 0L);
    CHECK(finite_ties > 0);
    CHECK(finite_ties_unequal_dist > 0);
    std::fprintf(stderr, "  %ld finite-T ties, %ld of them with unequal min-dist\n", finite_ties,
                 finite_ties_unequal_dist);
}
