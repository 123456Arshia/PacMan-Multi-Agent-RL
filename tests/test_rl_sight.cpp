// Sight reward (src/rl/shaping.hpp, build_batch, trainer keys sight_coef and sight_bonus):
// line of sight on hand maps (same row / column, blocked by a wall, through a wrap edge, same
// cell) and against a first-principles reference on real maps; the team quantity sight(s); variant
// A (sight potential) telescopes over n-step windows including windows ending at CAPTURE and
// TIMEOUT; variant B (per-step bonus) is the discounted sum over the window, 0 at terminal states;
// multi-map batches use every row's own map; both keys 0 leave the batch untouched; config parsing
// and divergence bounds; short trainer runs whose replay and logs keep the true reward.
#include "rl/learner.hpp"
#include "rl/replay.hpp"
#include "rl/shaping.hpp"
#include "rl/trainer.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"
#include "sim/sha256.hpp"
#include "test_sim_wrap_maps.hpp"

#include <torch/torch.h>

#include <cmath>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

// LibTorch defines a fatal CHECK macro; the harness macros must win.
#undef CHECK
#include "harness.hpp"

using namespace pm;
namespace fs = std::filesystem;

namespace {

// Bordered hand map ("blocks"):
//   row 1: columns 1..12 free except the wall at (1, 6)
//   row 3: columns 1..12 free
//   columns 1 and 12: rows 1..3 free (they join the two rows)
Maze blocks_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 1; c <= 12; c++) {
        g[1][static_cast<size_t>(c)] = '0';
        g[3][static_cast<size_t>(c)] = '0';
    }
    g[1][6] = '1';
    g[2][1] = '0';
    g[2][12] = '0';
    g[1][1] = 'p';
    return test::wrap::maze_from_grid(g, "blocks");
}

// Borderless hand map ("gap"): rows 1 and 3 span the full width (both wrap horizontally) except
// the wall at (1, 14); columns 0 and 28 join them through (2, 0) and (2, 28).
Maze gap_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 0; c < Maze::kCols; c++) {
        g[1][static_cast<size_t>(c)] = '0';
        g[3][static_cast<size_t>(c)] = '0';
    }
    g[1][14] = '1';
    g[2][0] = '0';
    g[2][28] = '0';
    g[3][0] = 'p';
    return test::wrap::maze_from_grid(g, "gap");
}

// Bordered hand map ("branch"): row 1, columns 1..10, and a side branch down column 5, rows 1..4.
Maze branch_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 1; c <= 10; c++)
        g[1][static_cast<size_t>(c)] = '0';
    for (int r = 1; r <= 4; r++)
        g[static_cast<size_t>(r)][5] = '0';
    g[1][1] = 'p';
    return test::wrap::maze_from_grid(g, "branch");
}

State make_state(const Maze& m, int r_pac, int c_pac, const std::vector<std::pair<int, int>>& gh,
                 int t = 0) {
    State s;
    s.k = static_cast<int>(gh.size());
    s.t = t;
    s.pac = m.cell_of(r_pac, c_pac);
    for (size_t i = 0; i < gh.size(); i++)
        s.ghost[i] = m.cell_of(gh[i].first, gh[i].second);
    return s;
}

bool los(const Maze& m, int r0, int c0, int r1, int c1) {
    const int a = m.cell_of(r0, c0), b = m.cell_of(r1, c1);
    if (a < 0 || b < 0) throw std::logic_error("los: not a cell");
    return line_of_sight(m, a, b);
}

// First-principles reference, written without Maze::neighbor: a and b are in the same row or
// column and every cell strictly between them is free, either along the direct segment or along
// the segment through the grid edge (the wrapped one). With a and b free, the wrapped segment
// being free includes both edge cells, which is the simulator's wrap-edge condition.
bool los_ref(const Maze& m, int a, int b) {
    if (a == b) return true;
    const int ra = m.row(a), ca = m.col(a), rb = m.row(b), cb = m.col(b);
    if (ra != rb && ca != cb) return false;
    const bool horiz = ra == rb;
    const int len = horiz ? Maze::kCols : Maze::kRows;
    const int pa = horiz ? ca : ra, pb = horiz ? cb : rb;
    auto free_at = [&](int pos) { return (horiz ? m.cell_of(ra, pos) : m.cell_of(pos, ca)) >= 0; };
    for (int dir : {1, -1}) {
        bool ok = true;
        // dir = +1 from a: the direct segment if pb > pa, else the wrapped one (and vice versa).
        for (int pos = ((pa + dir) % len + len) % len; pos != pb;
             pos = ((pos + dir) % len + len) % len)
            if (!free_at(pos)) {
                ok = false;
                break;
            }
        if (ok) return true;
    }
    return false;
}

// Pushes `count` joint steps of whole episodes as the trainer does (protocol-R starts, an
// epsilon-perturbed G2 chaser against P1, consecutive entries, done on CAPTURE and TIMEOUT).
// Episode e is played on mazes[e % mazes.size()] and pushed with that map index.
void fill_episodes(const std::vector<const Maze*>& mazes, Replay& r, int64_t count, int H,
                   uint64_t seed) {
    auto pac = make_scripted_pacman("P1");
    auto team = make_ghost_team("G2:0.3");
    const int k = r.k();
    int64_t pushed = 0;
    for (uint64_t e = 0; pushed < count; e++) {
        const int mi = static_cast<int>(e % mazes.size());
        const Maze& m = *mazes[static_cast<size_t>(mi)];
        Stream st(stream_key("test-rl-sight", seed, e));
        State s = sample_start(m, k, st);
        while (pushed < count) {
            const int pa = pac->act(m, s, st);
            int ga[4] = {0, 0, 0, 0};
            team->act(m, s, st, ga);
            const StepResult sr = step(m, s, pa, ga, H);
            r.push(s, ga, sr.reward, sr.next, sr.done, sr.type, mi);
            pushed++;
            if (sr.done) break;
            s = sr.next;
        }
    }
}

NStep opts(int n, double gamma, double shaping, double sight_coef, double sight_bonus) {
    NStep ns;
    ns.n = n;
    ns.gamma = gamma;
    ns.shaping_coef = shaping;
    ns.sight_coef = sight_coef;
    ns.sight_bonus = sight_bonus;
    return ns;
}

template <class F> bool throws_invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

std::vector<std::string> last_row_cells(const std::string& csv) {
    const std::string last = csv.substr(csv.rfind('\n', csv.size() - 2) + 1);
    std::vector<std::string> cols;
    std::string cell;
    for (char ch : last) {
        if (ch == ',' || ch == '\n') {
            cols.push_back(cell);
            cell.clear();
        } else {
            cell += ch;
        }
    }
    return cols;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// (1) Line of sight

PM_TEST(rl_sight_line_of_sight_hand_maps) {
    const Maze b = blocks_maze();
    REQUIRE(b.n() == 11 + 12 + 2);
    CHECK(!b.wraps());
    // Same row, nothing between / free cells between.
    CHECK(los(b, 1, 2, 1, 3));
    CHECK(los(b, 1, 1, 1, 5));
    CHECK(los(b, 3, 1, 3, 12));
    // Same row, blocked by the wall at (1, 6).
    CHECK(!los(b, 1, 2, 1, 10));
    CHECK(!los(b, 1, 5, 1, 7));
    // Same column through the free cell (2, 1) / (2, 12).
    CHECK(los(b, 1, 1, 3, 1));
    CHECK(los(b, 1, 12, 3, 12));
    CHECK(los(b, 1, 1, 2, 1));
    // Same column, blocked by the wall at (2, 5).
    CHECK(!los(b, 1, 5, 3, 5));
    // Neither the same row nor the same column.
    CHECK(!los(b, 1, 2, 3, 7));
    CHECK(!los(b, 2, 1, 1, 2));
    // Same cell.
    for (int c = 0; c < b.n(); c++)
        CHECK(line_of_sight(b, c, c));

    // Through a wrap edge: (1, 2) and (1, 26) are separated by the wall (1, 14) along the direct
    // segment, but the line through (1, 1), (1, 0) | (1, 28), (1, 27) is free.
    const Maze g = gap_maze();
    CHECK(g.wraps_horizontal());
    CHECK(los(g, 1, 2, 1, 26));
    CHECK(los(g, 1, 26, 1, 2));
    CHECK(los(g, 1, 0, 1, 28));  // neighbours across the edge
    CHECK(los(g, 1, 13, 1, 15)); // around the whole ring, the other way from the wall
    CHECK(los(g, 1, 2, 1, 13));  // direct
    CHECK(los(g, 3, 5, 3, 20));  // full ring: both ways free; the walk returns to its start
    CHECK(!los(g, 1, 5, 3, 5));  // same column, wall (2, 5) between; rows 1 and 3 are full loops
    CHECK(los(g, 1, 0, 3, 0));
    CHECK(!los(g, 1, 0, 3, 28));

    // Vertical wrap: on the tiny torus column 2 holds rows 18, 19, 0, 1, 2 only, so (18, 2) and
    // (2, 2) see each other through the top / bottom edge and not along rows 3..17.
    const Maze tw = test::wrap::tiny_wrap_maze();
    CHECK(tw.wraps_vertical());
    CHECK(los(tw, 18, 2, 2, 2));
    CHECK(los(tw, 2, 4, 2, 27)); // dead end (2, 4) leftwards across the horizontal edge
    CHECK(!los(tw, 18, 27, 2, 3));

    // A map without horizontal wrap edges in a row: no sight across the border.
    const Maze cor = blocks_maze();
    CHECK(!line_of_sight(cor, cor.cell_of(1, 1), cor.cell_of(3, 12)));
}

PM_TEST(rl_sight_line_of_sight_matches_reference) {
    std::vector<Maze> maps;
    maps.push_back(blocks_maze());
    maps.push_back(gap_maze());
    maps.push_back(branch_maze());
    maps.push_back(test::wrap::tiny_wrap_maze());
    maps.push_back(test::wrap::grid_wrap_maze());
    maps.push_back(test::wrap::hwrap_only_maze());
    maps.push_back(Maze::load(test::data_path("maps/loops_a.txt")));
    for (const Maze& m : maps) {
        int64_t seen = 0, unseen = 0, mismatches = 0, asym = 0;
        for (int a = 0; a < m.n(); a++)
            for (int b = 0; b < m.n(); b++) {
                const bool got = line_of_sight(m, a, b);
                mismatches += got != los_ref(m, a, b);
                asym += got != line_of_sight(m, b, a);
                (got ? seen : unseen)++;
            }
        CHECK_EQ(mismatches, static_cast<int64_t>(0));
        CHECK_EQ(asym, static_cast<int64_t>(0));
        CHECK(seen >= m.n());
        CHECK(unseen > 0);
    }
}

PM_TEST(rl_sight_fraction_and_potential) {
    const Maze b = blocks_maze();
    // Pac-Man at (1, 2). Ghost at (1, 4) sees it; ghost at (1, 9) is behind the wall; ghost at
    // (3, 2) is in the same column behind the wall (2, 2).
    CHECK_EQ(sight_count(b, make_state(b, 1, 2, {{1, 4}, {1, 9}})), 1);
    CHECK_EQ(sight_fraction(b, make_state(b, 1, 2, {{1, 4}, {1, 9}})), 0.5);
    CHECK_EQ(sight_fraction(b, make_state(b, 1, 2, {{1, 4}, {1, 1}})), 1.0);
    CHECK_EQ(sight_fraction(b, make_state(b, 1, 2, {{3, 2}, {1, 9}})), 0.0);
    CHECK_EQ(sight_fraction(b, make_state(b, 1, 2, {{1, 2}})), 1.0); // same cell, k = 1
    CHECK_NEAR(sight_fraction(b, make_state(b, 1, 2, {{1, 4}, {1, 9}, {1, 1}})), 2.0 / 3.0, 1e-15);
    CHECK_EQ(sight_fraction(b, make_state(b, 1, 2, {{1, 4}, {1, 5}, {1, 3}, {1, 1}})), 1.0);
    // The time step does not enter.
    CHECK_EQ(sight_fraction(b, make_state(b, 1, 2, {{1, 4}, {1, 9}}, 41)), 0.5);
    // Potential: coef * sight, >= 0, exactly 0 for coef 0.
    const State s = make_state(b, 1, 2, {{1, 4}, {1, 9}});
    CHECK_EQ(sight_potential(b, s, 0.3), 0.3 * 0.5);
    CHECK_EQ(sight_potential(b, s, 0.0), 0.0);
    CHECK_EQ(sight_potential(b, make_state(b, 1, 2, {{3, 2}, {1, 9}}), 0.3), 0.0);
    CHECK_EQ(sight_potential(b, make_state(b, 1, 2, {{1, 4}, {1, 1}}), 0.3), 0.3);
}

// ---------------------------------------------------------------------------------------------
// (2) Hand-built windows: literal values of both variants

PM_TEST(rl_sight_hand_window_values) {
    // branch map, k = 2, Pac-Man stays at (1, 1). Ghost 1 oscillates between (1, 10) and (1, 9)
    // and always sees Pac-Man. Ghost 0 starts at the end of the side branch (4, 5), walks up to
    // (1, 5) (three steps, out of sight until it enters row 1), then left and captures:
    //   state index t :   0      1      2      3      4      5      6      7
    //   ghost 0       : (4,5)  (3,5)  (2,5)  (1,5)  (1,4)  (1,3)  (1,2)  capture
    //   sight(s_t)    :  1/2    1/2    1/2     1      1      1      1    terminal
    const Maze m = branch_maze();
    const int k = 2;
    const double gamma = 0.99, c = 0.4, bonus = 0.05;
    auto moves = [](int i, int* ga) {
        ga[0] = i < 3 ? UP : LEFT;
        ga[1] = i % 2 == 0 ? LEFT : RIGHT;
    };
    auto play = [&](Replay& r, int H) {
        State s = make_state(m, 1, 1, {{4, 5}, {1, 10}});
        for (int i = 0;; i++) {
            int ga[4] = {0, 0, 0, 0};
            moves(i, ga);
            const StepResult sr = step(m, s, STAY, ga, H);
            r.push(s, ga, sr.reward, sr.next, sr.done, sr.type);
            if (sr.done) return sr;
            s = sr.next;
        }
    };
    Replay r(32, k);
    const StepResult end = play(r, 100);
    CHECK(end.captured);
    REQUIRE(r.size() == 7);
    const double sight[8] = {0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 0.0 /* terminal */};
    for (int t = 0; t < 7; t++)
        CHECK_EQ(sight_fraction(m, r.state(t)), sight[t]);

    std::vector<int64_t> idx{0, 1, 2, 3, 4, 5, 6};
    const double g2 = gamma * gamma, g3 = g2 * gamma;

    // Variant B, n = 3: R' = R + sum_j gamma^j * bonus * sight(s_{t+j+1}), 0 at the terminal.
    {
        const JointBatch jb = build_batch(m, r, idx, 100, opts(3, gamma, 0.0, 0.0, bonus));
        REQUIRE(jb.bonus.defined());
        CHECK(!jb.shaping.defined());
        CHECK_EQ(jb.sight_bonus, bonus);
        // Window from entry 0: next states s_1, s_2, s_3.
        CHECK_NEAR(jb.reward[0].item<float>(), bonus * (0.5 + gamma * 0.5 + g2 * 1.0), 1e-7);
        // Entry 1: s_2, s_3, s_4.
        CHECK_NEAR(jb.reward[1].item<float>(), bonus * (0.5 + gamma * 1.0 + g2 * 1.0), 1e-7);
        // Entry 3: s_4, s_5, s_6, all in sight.
        CHECK_NEAR(jb.reward[3].item<float>(), bonus * (1.0 + gamma + g2), 1e-7);
        // Entry 4: s_5, s_6, then the capture (true reward gamma^2, no bonus at the terminal).
        CHECK_NEAR(jb.reward[4].item<float>(), g2 + bonus * (1.0 + gamma), 1e-7);
        CHECK_NEAR(jb.bonus[4].item<float>(), bonus * (1.0 + gamma), 1e-7);
        // Entry 5: s_6, capture. Entry 6: the capture step alone gets no bonus at all.
        CHECK_NEAR(jb.reward[5].item<float>(), gamma + bonus, 1e-7);
        CHECK_EQ(jb.reward[6].item<float>(), 1.0f);
        CHECK_EQ(jb.bonus[6].item<float>(), 0.0f);
        // n = 1: r + bonus * sight(s_{t+1}).
        const JointBatch j1 = build_batch(m, r, idx, 100, opts(1, gamma, 0.0, 0.0, bonus));
        CHECK_EQ(j1.gamma, 0.0); // the one-step bonus needs no gamma
        for (int t = 0; t < 7; t++)
            CHECK_NEAR(j1.reward[t].item<float>(), (t == 6 ? 1.0 : 0.0) + bonus * sight[t + 1],
                       1e-7);
    }
    // Variant A, n = 3: R' = R + gamma^m (1 - d) Phi(s_m) - Phi(s_0), Phi = c * sight.
    {
        const JointBatch jb = build_batch(m, r, idx, 100, opts(3, gamma, 0.0, c, 0.0));
        REQUIRE(jb.shaping.defined());
        CHECK(!jb.bonus.defined());
        CHECK_EQ(jb.sight_coef, c);
        CHECK_EQ(jb.gamma, gamma);
        CHECK_NEAR(jb.reward[0].item<float>(), g3 * c * 1.0 - c * 0.5, 1e-7); // gains sight
        CHECK_NEAR(jb.reward[3].item<float>(), g3 * c - c, 1e-7);             // keeps it
        CHECK_NEAR(jb.reward[4].item<float>(), g2 - c, 1e-7); // capture: Phi(terminal) = 0
        CHECK_NEAR(jb.reward[6].item<float>(), 1.0 - c, 1e-7);
        const JointBatch j1 = build_batch(m, r, idx, 100, opts(1, gamma, 0.0, c, 0.0));
        CHECK_EQ(j1.gamma, gamma); // recorded for Learner::update, as for shaping_coef
        for (int t = 0; t < 7; t++)
            CHECK_NEAR(j1.reward[t].item<float>(),
                       (t == 6 ? 1.0 : 0.0) + gamma * c * sight[t + 1] - c * sight[t], 1e-7);
    }
    // TIMEOUT: the same moves with H = 3 end at entry 2 (s_3 is terminal by time).
    {
        Replay rt(32, k);
        const StepResult e3 = play(rt, 3);
        CHECK(e3.timeout);
        REQUIRE(rt.size() == 3);
        const std::vector<int64_t> i3{0, 1, 2};
        const JointBatch jb = build_batch(m, rt, i3, 3, opts(3, gamma, 0.0, 0.0, bonus));
        CHECK_NEAR(jb.reward[0].item<float>(), bonus * (0.5 + gamma * 0.5), 1e-7); // s_3: none
        CHECK_NEAR(jb.reward[1].item<float>(), bonus * 0.5, 1e-7);
        CHECK_EQ(jb.reward[2].item<float>(), 0.0f);
        const JointBatch ja = build_batch(m, rt, i3, 3, opts(3, gamma, 0.0, c, 0.0));
        for (int t = 0; t < 3; t++) // every window ends at the timeout: R' = -Phi(s_t)
            CHECK_NEAR(ja.reward[t].item<float>(), -c * 0.5, 1e-7);
    }
    // Both variants and the BFS potential together add up.
    {
        const double cb = 0.6;
        const JointBatch all = build_batch(m, r, idx, 100, opts(3, gamma, cb, c, bonus));
        const JointBatch pa = build_batch(m, r, idx, 100, opts(3, gamma, cb, 0.0, 0.0));
        const JointBatch pb = build_batch(m, r, idx, 100, opts(3, gamma, 0.0, c, 0.0));
        const JointBatch pc = build_batch(m, r, idx, 100, opts(3, gamma, 0.0, 0.0, bonus));
        const JointBatch p0 = build_batch(m, r, idx, 100, opts(3, gamma, 0.0, 0.0, 0.0));
        for (int t = 0; t < 7; t++) {
            const double R = p0.reward[t].item<float>();
            const double want = R + (pa.reward[t].item<float>() - R) +
                                (pb.reward[t].item<float>() - R) + (pc.reward[t].item<float>() - R);
            CHECK_NEAR(all.reward[t].item<float>(), want, 1e-6);
            CHECK_NEAR(all.shaping[t].item<float>(),
                       pa.shaping[t].item<float>() + pb.shaping[t].item<float>(), 1e-6);
            CHECK_NEAR(all.bonus[t].item<float>(), pc.bonus[t].item<float>(), 1e-7);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// (3) Random episodes: telescoping (A) and discounted sum (B) on every window kind

PM_TEST(rl_sight_nstep_windows_random_episodes) {
    const Maze m = Maze::load(test::data_path("maps/loops_a.txt"));
    const int H = 25, k = 2;
    const double gamma = 0.99, c = 0.7, bonus = 0.03, cb = 0.5;
    Replay r(4000, k);
    fill_episodes({&m}, r, 3001, H, 3);
    const int64_t newest = (r.pushed() - 1) % r.capacity();
    std::vector<int64_t> idx;
    for (int64_t i = 0; i < r.size(); i++)
        idx.push_back(i);
    auto phi = [&](const State& s) { return sight_potential(m, s, c); };
    auto phib = [&](const State& s) { return shaping_potential(m, s, cb); };
    for (int n : {1, 3, 5}) {
        const JointBatch plain = build_batch(m, r, idx, H, opts(n, gamma, 0.0, 0.0, 0.0));
        const JointBatch ja = build_batch(m, r, idx, H, opts(n, gamma, 0.0, c, 0.0));
        const JointBatch jb = build_batch(m, r, idx, H, opts(n, gamma, 0.0, 0.0, bonus));
        const JointBatch jab = build_batch(m, r, idx, H, opts(n, gamma, cb, c, bonus));
        int ends_capture = 0, ends_timeout = 0, ends_newest = 0, full = 0;
        int a_nonzero = 0, b_nonzero = 0, b_partial = 0;
        for (size_t row = 0; row < idx.size(); row++) {
            const int64_t i = idx[row];
            const auto bi = static_cast<int64_t>(row);
            // Per-step rewards of both variants, summed with gamma^j over the window.
            double R = 0.0, gp = 1.0, sumA = 0.0, sumB = 0.0, sumAB = 0.0;
            int64_t j = i;
            int mstep = 0;
            bool d = false;
            while (true) {
                const double rj = r.reward(j);
                const bool dj = r.done(j);
                const State sj = r.state(j), sn = r.next_state(j);
                const double shA = gamma * (dj ? 0.0 : phi(sn)) - phi(sj);
                const double shBfs = gamma * (dj ? 0.0 : phib(sn)) - phib(sj);
                const double bj = dj ? 0.0 : bonus * sight_fraction(m, sn);
                R += gp * rj;
                sumA += gp * (rj + shA);
                sumB += gp * (rj + bj);
                sumAB += gp * (rj + shA + shBfs + bj);
                gp *= gamma;
                mstep++;
                d = dj;
                if (dj || mstep == n || j == newest) break;
                j++;
            }
            CHECK_EQ(plain.reward[bi].item<float>(), static_cast<float>(R));
            CHECK_NEAR(ja.reward[bi].item<float>(), sumA, 1e-6);
            // The telescoped closed form of variant A.
            const double tele = R + gp * (d ? 0.0 : phi(r.next_state(j))) - phi(r.state(i));
            CHECK_NEAR(sumA, tele, 1e-12);
            CHECK_NEAR(ja.shaping[bi].item<float>(), tele - R, 1e-6);
            CHECK_NEAR(jb.reward[bi].item<float>(), sumB, 1e-6);
            CHECK_NEAR(jb.bonus[bi].item<float>(), sumB - R, 1e-6);
            CHECK(jb.bonus[bi].item<float>() >= 0.0f);
            CHECK_NEAR(jab.reward[bi].item<float>(), sumAB, 1e-6);
            // The window does not depend on the reward options.
            CHECK_EQ(ja.done[bi].item<bool>(), d);
            CHECK_EQ(jb.done[bi].item<bool>(), d);
            if (n > 1) {
                CHECK_EQ(ja.steps[bi].item<int64_t>(), static_cast<int64_t>(mstep));
                CHECK_EQ(jb.steps[bi].item<int64_t>(), static_cast<int64_t>(mstep));
            }
            a_nonzero += std::abs(tele - R) > 1e-9;
            b_nonzero += sumB - R > 1e-9;
            const double frac = (sumB - R) / bonus;
            b_partial += n == 1 && std::abs(frac - 0.5) < 1e-9;
            if (d && r.capture_type(j) != CaptureType::None) {
                // Ends at CAPTURE: A gives gamma^{m-1} - Phi(s_0); the capture step has no bonus.
                CHECK_NEAR(ja.reward[bi].item<float>(),
                           std::pow(gamma, mstep - 1) - phi(r.state(i)), 1e-6);
                if (mstep == 1) CHECK_EQ(jb.reward[bi].item<float>(), 1.0f);
                ends_capture++;
            } else if (d) {
                // Ends at TIMEOUT: A gives -Phi(s_0) <= 0.
                CHECK_EQ(ja.reward[bi].item<float>(), static_cast<float>(0.0 - phi(r.state(i))));
                CHECK(ja.reward[bi].item<float>() <= 0.0f);
                if (mstep == 1) CHECK_EQ(jb.reward[bi].item<float>(), 0.0f);
                ends_timeout++;
            } else if (j == newest && mstep < n) {
                ends_newest++;
            } else {
                full++;
            }
        }
        CHECK(ends_capture >= 20);
        CHECK(ends_timeout >= 5);
        if (n > 1) CHECK(ends_newest >= 1);
        CHECK(full >= 500);
        CHECK(a_nonzero >= 100);
        CHECK(b_nonzero >= 100);
        if (n == 1) CHECK(b_partial >= 20); // exactly one of the two ghosts sees Pac-Man
        // Every tensor other than the reward is the unshaped batch's.
        for (const JointBatch* q : {&ja, &jb, &jab}) {
            CHECK(torch::equal(q->obs.planes, plain.obs.planes));
            CHECK(torch::equal(q->next_obs.planes, plain.next_obs.planes));
            CHECK(torch::equal(q->actions, plain.actions));
            CHECK(torch::equal(q->done, plain.done));
            if (n > 1) CHECK(torch::equal(q->discount, plain.discount));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// (4) Multi-map batches: every row uses its own map's walls

PM_TEST(rl_sight_multimap_row_uses_own_map) {
    // A borderless wrap map (281 cells) first and a bordered map (144 cells) second, so that
    // evaluating the sight on mazes.front() for a row of the second map would read valid cells
    // of another maze.
    const Maze w = test::wrap::grid_wrap_maze();
    const Maze a = Maze::load(test::data_path("maps/loops_a.txt"));
    REQUIRE(w.n() > a.n());
    const std::vector<const Maze*> mazes{&w, &a};
    const int H = 20, k = 2;
    const double gamma = 0.99, c = 0.6, bonus = 0.04;
    Replay r(3000, k);
    fill_episodes(mazes, r, 3000, H, 17);
    const int64_t cap = r.capacity();
    const int64_t newest = (r.pushed() - 1) % cap;
    // sight from first principles (los_ref) on a given maze.
    auto sight_ref = [&](const Maze& mz, const State& s) {
        int cnt = 0;
        for (int g = 0; g < s.k; g++)
            cnt += los_ref(mz, s.ghost[static_cast<size_t>(g)], s.pac);
        return static_cast<double>(cnt) / s.k;
    };
    for (int n : {1, 3}) {
        std::vector<int64_t> idx;
        for (int64_t i = 0; i < r.size(); i += 3)
            idx.push_back(i);
        const JointBatch plain = build_batch(mazes, r, idx, H, opts(n, gamma, 0.0, 0.0, 0.0));
        const JointBatch ja = build_batch(mazes, r, idx, H, opts(n, gamma, 0.0, c, 0.0));
        const JointBatch jb = build_batch(mazes, r, idx, H, opts(n, gamma, 0.0, 0.0, bonus));
        int rows_map[2] = {0, 0};
        int discriminating = 0; // rows of map 1 whose sight on map 0 would differ
        for (size_t b = 0; b < idx.size(); b++) {
            const int64_t i = idx[b];
            const auto bi = static_cast<int64_t>(b);
            const size_t mi = r.at(i).map;
            REQUIRE(mi < mazes.size());
            const Maze& m = *mazes[mi];
            rows_map[mi]++;
            int64_t last = i;
            double R = r.reward(i), gp = gamma;
            bool d = r.done(i);
            double bsum = d ? 0.0 : bonus * sight_ref(m, r.next_state(i));
            int mstep = 1;
            while (mstep < n && !d && last != newest) {
                last = (last + 1) % cap;
                CHECK_EQ(static_cast<size_t>(r.at(last).map), mi);
                R += gp * r.reward(last);
                d = r.done(last);
                bsum += gp * (d ? 0.0 : bonus * sight_ref(m, r.next_state(last)));
                gp *= gamma;
                mstep++;
            }
            const State s0 = r.state(i);
            const double phi0 = c * sight_ref(m, s0);
            const double phim = d ? 0.0 : c * sight_ref(m, r.next_state(last));
            CHECK_NEAR(ja.reward[bi].item<float>(), R + gp * phim - phi0, 1e-6);
            CHECK_NEAR(jb.reward[bi].item<float>(), R + bsum, 1e-6);
            CHECK_EQ(plain.reward[bi].item<float>(), static_cast<float>(R));
            if (mi == 1 && sight_ref(w, s0) != sight_ref(a, s0)) discriminating++;
        }
        CHECK(rows_map[0] >= 20);
        CHECK(rows_map[1] >= 20);
        // The check above is sensitive to evaluating the sight on the wrong map.
        CHECK(discriminating >= 10);
    }
}

// ---------------------------------------------------------------------------------------------
// (5) Both keys 0: nothing is evaluated, the batch and the learner are untouched

PM_TEST(rl_sight_zero_is_identical) {
    const NStep def;
    CHECK_EQ(def.sight_coef, 0.0);
    CHECK_EQ(def.sight_bonus, 0.0);
    const LearnerConfig ldef;
    CHECK_EQ(ldef.sight_coef, 0.0);
    CHECK_EQ(ldef.sight_bonus, 0.0);
    const Maze m = Maze::load(test::data_path("maps/loops_a.txt"));
    const int H = 25, k = 2;
    Replay r(600, k);
    fill_episodes({&m}, r, 600, H, 9);
    Stream st(stream_key("test-rl-sight", 1, 0));
    const std::vector<int64_t> idx = r.sample(64, st);
    for (int n : {1, 3})
        for (double cb : {0.0, 0.5}) {
            // The positional form used before the keys existed, and explicit zeros.
            const JointBatch before = build_batch(m, r, idx, H, NStep{n, 0.99, cb});
            const JointBatch zero = build_batch(m, r, idx, H, opts(n, 0.99, cb, 0.0, 0.0));
            CHECK(torch::equal(before.reward, zero.reward));
            CHECK_EQ(zero.sight_coef, 0.0);
            CHECK_EQ(zero.sight_bonus, 0.0);
            CHECK(!zero.bonus.defined());
            CHECK_EQ(zero.shaping.defined(), cb != 0.0);
            if (cb != 0.0) CHECK(torch::equal(before.shaping, zero.shaping));
            CHECK_EQ(zero.gamma, (n > 1 || cb != 0.0) ? 0.99 : 0.0);
            // And the reward options do change the reward when on (so the equality is not vacuous).
            CHECK(!torch::equal(before.reward,
                                build_batch(m, r, idx, H, opts(n, 0.99, cb, 0.3, 0.0)).reward));
            CHECK(!torch::equal(before.reward,
                                build_batch(m, r, idx, H, opts(n, 0.99, cb, 0.0, 0.3)).reward));
        }
    // Invalid options.
    for (double bad : {-0.1, std::nan(""), HUGE_VAL}) {
        CHECK(throws_invalid([&] { build_batch(m, r, idx, H, opts(3, 0.99, 0.0, bad, 0.0)); }));
        CHECK(throws_invalid([&] { build_batch(m, r, idx, H, opts(3, 0.99, 0.0, 0.0, bad)); }));
        CHECK(throws_invalid([&] {
            LearnerConfig c;
            c.sight_coef = bad;
            c.threads = 1;
            Learner l(c);
        }));
        CHECK(throws_invalid([&] {
            LearnerConfig c;
            c.sight_bonus = bad;
            c.threads = 1;
            Learner l(c);
        }));
    }
    // A learner refuses a batch built with other sight settings; every arm trains on its own.
    for (Arm arm : {Arm::VDN, Arm::Shared, Arm::Independent}) {
        LearnerConfig c;
        c.arm = arm;
        c.k = k;
        c.H = H;
        c.nstep = 3;
        c.sight_coef = 0.3;
        c.sight_bonus = 0.02;
        c.seed = 5;
        c.threads = 1;
        Learner l(c);
        const NStep ns = l.nstep_options();
        CHECK_EQ(ns.sight_coef, 0.3);
        CHECK_EQ(ns.sight_bonus, 0.02);
        CHECK(throws_invalid(
            [&] { l.update(build_batch(m, r, idx, H, opts(3, 0.99, 0.0, 0.0, 0.02))); }));
        CHECK(throws_invalid(
            [&] { l.update(build_batch(m, r, idx, H, opts(3, 0.99, 0.0, 0.3, 0.0))); }));
        CHECK(throws_invalid(
            [&] { l.update(build_batch(m, r, idx, H, opts(3, 0.99, 0.0, 0.0, 0.0))); }));
        const UpdateStats us = l.update(m, r, idx);
        CHECK(std::isfinite(us.loss));
    }
}

// ---------------------------------------------------------------------------------------------
// (6) Configuration and divergence bounds

PM_TEST(rl_sight_config_parsing_and_bounds) {
    const TrainConfig def;
    CHECK_EQ(def.sight_coef, 0.0);
    CHECK_EQ(def.sight_bonus, 0.0);
    const TrainConfig e3 =
        train_config_from(load_key_values(test::data_path("configs/e3_template.cfg")));
    CHECK_EQ(e3.sight_coef, 0.0);
    CHECK_EQ(e3.sight_bonus, 0.0);
    // Off: the canonical text does not mention the keys (run.txt stays as before).
    const std::string t0 = train_config_text(e3);
    CHECK(t0.find("sight") == std::string::npos);
    CHECK_EQ(
        train_config_text(train_config_from(parse_key_values("sight_coef=0\nsight_bonus=0\n"))),
        train_config_text(def));
    // On: recorded and round-trips.
    const TrainConfig on =
        train_config_from(parse_key_values("sight_coef=0.25\nsight_bonus=0.005\n"));
    CHECK_EQ(on.sight_coef, 0.25);
    CHECK_EQ(on.sight_bonus, 0.005);
    const std::string t1 = train_config_text(on);
    CHECK(t1.find("\nsight_coef=0.25\n") != std::string::npos);
    CHECK(t1.find("\nsight_bonus=0.005\n") != std::string::npos);
    CHECK_EQ(train_config_text(train_config_from(parse_key_values(t1))), t1);
    const TrainConfig only_a = train_config_from(parse_key_values("sight_coef=0.25\n"));
    CHECK(train_config_text(only_a).find("sight_bonus") == std::string::npos);
    for (const char* bad :
         {"sight_coef=-0.1\n", "sight_coef=-1e-300\n", "sight_coef=nan\n", "sight_coef=inf\n",
          "sight_coef=x\n", "sight_coef=\n", "sight_bonus=-0.1\n", "sight_bonus=-1e-300\n",
          "sight_bonus=nan\n", "sight_bonus=inf\n", "sight_bonus=x\n", "sight_bonus=\n"})
        CHECK(throws_invalid([&] { train_config_from(parse_key_values(bad)); }));

    auto stats = [](double lo, double hi) {
        UpdateStats st;
        st.loss = 0.01;
        st.fitted_min = lo;
        st.fitted_max = hi;
        st.fitted_mean = 0.5 * (lo + hi);
        return st;
    };
    // Off: the bounds are the configured ones exactly.
    CHECK_EQ(div_lo_effective(e3), e3.div_lo);
    CHECK_EQ(div_hard_lo_effective(e3), -e3.div_hard);
    CHECK_EQ(div_hi_effective(e3), e3.div_hi);
    CHECK_EQ(div_hard_hi_effective(e3), e3.div_hard);
    CHECK_EQ(sight_bonus_bound(e3), 0.0);
    // Variant A: Phi in [0, c], shaped values are Q - Phi: the LOWER bounds move down by c.
    TrainConfig a = e3;
    a.sight_coef = 0.5;
    CHECK_EQ(div_lo_effective(a), -1.5);
    CHECK_EQ(div_hard_lo_effective(a), -10.5);
    CHECK_EQ(div_hi_effective(a), 2.0);
    CHECK_EQ(div_hard_hi_effective(a), 10.0);
    CHECK(diverged(stats(-1.4, 1.0), e3));
    CHECK(!diverged(stats(-1.4, 1.0), a));
    CHECK(diverged(stats(-1.6, 1.0), a));
    CHECK(diverged(stats(0.0, 2.1), a)); // the upper bound does not move
    int64_t streak = 0;
    CHECK(divergence_stop(stats(-10.3, 0.0), e3, streak));
    streak = 0;
    CHECK(!divergence_stop(stats(-10.3, 0.0), a, streak));
    CHECK(divergence_stop(stats(-10.6, 0.0), a, streak));
    CHECK(divergence_stop(stats(0.0, 10.1), a, streak));
    // With the BFS potential as well: Phi in [-shaping_coef, sight_coef].
    TrainConfig ab = a;
    ab.shaping_coef = 0.25;
    CHECK_EQ(div_lo_effective(ab), -1.5);
    CHECK_EQ(div_hi_effective(ab), 2.25);
    // Variant B: the bonus return is at most b * sum_{j<H} gamma^j; the UPPER bounds move up.
    TrainConfig b = e3;
    b.sight_bonus = 0.01;
    REQUIRE(b.gamma == 0.99 && b.H == 100);
    const double G = (1.0 - std::pow(0.99, 100)) / 0.01; // 63.397
    CHECK_NEAR(G, 63.397, 1e-3);
    CHECK_NEAR(sight_bonus_bound(b), 0.01 * G, 1e-12);
    CHECK_NEAR(div_hi_effective(b), 2.0 + 0.01 * G, 1e-12);
    CHECK_NEAR(div_hard_hi_effective(b), 10.0 + 0.01 * G, 1e-12);
    CHECK_EQ(div_lo_effective(b), -1.0);
    CHECK_EQ(div_hard_lo_effective(b), -10.0);
    CHECK(diverged(stats(0.0, 2.5), e3));
    CHECK(!diverged(stats(0.0, 2.5), b));
    CHECK(diverged(stats(0.0, 2.7), b));
    // gamma = 1: the sum is H.
    TrainConfig b1 = b;
    b1.gamma = 1.0;
    CHECK_NEAR(sight_bonus_bound(b1), 0.01 * 100, 1e-12);
}

// ---------------------------------------------------------------------------------------------
// (7) Trainer: each variant on its own; true-reward replay and logs; run.txt records

namespace {

struct ShortRun {
    TrainResult res;
    std::string run, log, extra; // extra: the SnapshotMeta::extra of snap_900.pt
    int batches = 0, changed_rows = 0;
    bool true_rewards = true, rebuilt_equal = true;
};

ShortRun short_run(const std::string& name, const std::vector<std::string>& extra, double sc,
                   double sb) {
    const fs::path out = fs::temp_directory_path() / "pm_test_rl_sight" / name;
    fs::remove_all(out);
    KeyValues kv = load_key_values(test::data_path("configs/smoke.cfg"));
    std::vector<std::string> ov{"opponent=P1",   "steps=900",     "warmup=500",
                                "val_every=900", "log_every=300", "out_dir=" + out.string()};
    ov.insert(ov.end(), extra.begin(), extra.end());
    apply_overrides(kv, ov);
    const TrainConfig cfg = train_config_from(kv);
    ShortRun sr;
    TrainHooks hooks;
    hooks.on_batch = [&](const Replay& rp, const std::vector<int64_t>& idx, const JointBatch& jb,
                         const std::vector<const Maze*>& mazes) {
        sr.batches++;
        for (int64_t i : idx)
            sr.true_rewards = sr.true_rewards && (rp.reward(i) == 0.0 || rp.reward(i) == 1.0) &&
                              (rp.reward(i) == 1.0) == (rp.capture_type(i) != CaptureType::None);
        const JointBatch again = build_batch(mazes, rp, idx, cfg.H, opts(3, 0.99, 0.0, sc, sb));
        const JointBatch plain = build_batch(mazes, rp, idx, cfg.H, opts(3, 0.99, 0.0, 0.0, 0.0));
        sr.rebuilt_equal = sr.rebuilt_equal && jb.sight_coef == sc && jb.sight_bonus == sb &&
                           jb.shaping.defined() == (sc > 0.0) && jb.bonus.defined() == (sb > 0.0) &&
                           torch::equal(jb.reward, again.reward);
        sr.changed_rows += (jb.reward != plain.reward).sum().item<int>();
    };
    sr.res = train(cfg, PM_SOURCE_DIR, false, false, &hooks);
    sr.run = read_file((out / "run.txt").string());
    sr.log = read_file((out / "train_log.csv").string());
    // One validation at the last step writes the run's only snapshot.
    const fs::path snap = out / "snap_900.pt";
    REQUIRE(fs::exists(snap));
    sr.extra = read_snapshot_meta(snap.string()).extra;
    return sr;
}

void check_true_reward_logs(const ShortRun& sr) {
    CHECK_EQ(sr.res.status, std::string("OK"));
    CHECK_EQ(sr.batches, (900 - 500) / 4);
    CHECK(sr.true_rewards);
    CHECK(sr.rebuilt_equal);
    CHECK(sr.changed_rows > 0);
    CHECK(sr.res.captures > 0);
    CHECK(sr.run.find("training_captures=" + std::to_string(sr.res.captures) + "\n") !=
          std::string::npos);
    // replay_captures of the last log row equals the trainer's true capture count (the replay is
    // never overwritten in 900 steps).
    const std::vector<std::string> cols = last_row_cells(sr.log);
    REQUIRE(cols.size() >= 13);
    CHECK_EQ(cols[0], std::string("900"));
    CHECK_EQ(cols[12], std::to_string(sr.res.captures));
}

} // namespace

PM_TEST(rl_sight_train_short_run_potential) {
    const ShortRun sr = short_run("potential", {"sight_coef=0.5"}, 0.5, 0.0);
    check_true_reward_logs(sr);
    CHECK(sr.run.find("\nsight_coef=0.5\n") != std::string::npos);
    CHECK(sr.run.find("\nsight_bonus") == std::string::npos);
    CHECK(sr.run.find("sight_potential=") != std::string::npos);
    CHECK(sr.run.find("reward_divergence_bounds=[-1.5, 2] hard [-10.5, 10] (lower bounds lowered "
                      "by sight_coef") != std::string::npos);
    // Only the clause of the key that is on; and no bare "shaping=off" next to a potential.
    CHECK(sr.run.find("upper bounds raised") == std::string::npos);
    CHECK(sr.run.find("\nshaping=off\n") == std::string::npos);
    CHECK(sr.run.find("\nshaping=bfs term off") != std::string::npos);
    CHECK(sr.run.find("Phi(s) = 0.5 * ") != std::string::npos);
    CHECK(sr.run.find("(no bfs term)") != std::string::npos);
    // Snapshot extra records the key that is on, and only it.
    CHECK(sr.extra.find("\nsight_coef=0.5\n") != std::string::npos);
    CHECK(sr.extra.find("sight_bonus") == std::string::npos);
}

PM_TEST(rl_sight_train_short_run_bonus) {
    const ShortRun sr = short_run("bonus", {"sight_bonus=0.01"}, 0.0, 0.01);
    check_true_reward_logs(sr);
    CHECK(sr.run.find("\nsight_bonus=0.01\n") != std::string::npos);
    CHECK(sr.run.find("\nsight_coef=") == std::string::npos);
    CHECK(sr.run.find("\nsight_potential=") == std::string::npos);
    CHECK(sr.run.find("sight_bonus_reward=") != std::string::npos);
    CHECK(sr.run.find("NOT potential-based") != std::string::npos);
    CHECK(sr.run.find("reward_divergence_bounds=[-1, 2.63396") != std::string::npos);
    CHECK(sr.run.find("upper bounds raised by sight_bonus") != std::string::npos);
    CHECK(sr.run.find("lower bounds lowered") == std::string::npos);
    CHECK(sr.run.find("upper bounds raised by shaping_coef") == std::string::npos);
    CHECK(sr.run.find("\nshaping=off\n") != std::string::npos); // no potential in force
    CHECK(sr.extra.find("\nsight_bonus=0.01\n") != std::string::npos);
    CHECK(sr.extra.find("sight_coef") == std::string::npos);
}

PM_TEST(rl_sight_train_short_run_same_captures_as_off) {
    // The same seed with and without the sight keys: before the first update (warm-up, epsilon 1)
    // nothing depends on the reward options, so the first log row (300 joint steps) is identical;
    // an off run prints nothing about sight.
    const ShortRun off = short_run("off", {}, 0.0, 0.0);
    CHECK_EQ(off.res.status, std::string("OK"));
    CHECK_EQ(off.changed_rows, 0);
    CHECK(off.run.find("\nsight_") == std::string::npos);
    CHECK(off.run.find("reward_divergence_bounds") == std::string::npos);
    CHECK(off.run.find("\nshaping=off\n") != std::string::npos);
    CHECK(off.extra.find("sight") == std::string::npos);
    CHECK(off.extra.find("lr=") != std::string::npos); // the extra was read
    const ShortRun a = short_run("potential2", {"sight_coef=0.5"}, 0.5, 0.0);
    auto row = [](const std::string& csv, int line) {
        size_t pos = 0;
        for (int i = 0; i < line; i++)
            pos = csv.find('\n', pos) + 1;
        return csv.substr(pos, csv.find('\n', pos) - pos);
    };
    CHECK_EQ(row(off.log, 0), row(a.log, 0)); // header
    const std::string r_off = row(off.log, 1);
    CHECK(r_off.rfind("300,", 0) == 0);
    CHECK_EQ(r_off, row(a.log, 1));
    CHECK(off.log != a.log); // later rows carry the loss and fitted values of other targets
}
