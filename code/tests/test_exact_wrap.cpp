// Exact module on a borderless (wrap-around) maze: the forced-time table against a brute force
// through pm::step, P5 consistency with the table, and exact policy evaluation against a brute
// force (the same style as test_exact_eval.cpp, on tests/test_sim_wrap_maps.hpp's tiny map).
#include "exact/exact.hpp"
#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "exact/p5.hpp"
#include "harness.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/startset.hpp"
#include "test_sim_wrap_maps.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

using namespace pm;

namespace {

struct Space {
    int n;
    explicit Space(const Maze& m) : n(m.n()) {}
    size_t N() const { return static_cast<size_t>(n) * n * n; }
    size_t idx(const State& s) const {
        return (static_cast<size_t>(s.pac) * n + s.ghost[0]) * n + s.ghost[1];
    }
    State state(size_t i) const {
        State s;
        s.k = 2;
        s.pac = static_cast<int>(i / (static_cast<size_t>(n) * n));
        s.ghost[0] = static_cast<int>(i / n % n);
        s.ghost[1] = static_cast<int>(i % n);
        return s;
    }
    static bool terminal(const State& s) { return s.pac == s.ghost[0] || s.pac == s.ghost[1]; }
};

// Forced-capture time by brute force through pm::step: sweep t sets every unset non-terminal
// state where, for every Pac-Man option, some joint ghost reply captures or reaches a state set in
// an earlier sweep.
std::vector<uint16_t> brute_forced_table(const Maze& m, int* sweeps) {
    const Space sp(m);
    std::vector<uint16_t> W(sp.N(), UINT16_MAX);
    for (size_t i = 0; i < sp.N(); i++)
        if (Space::terminal(sp.state(i))) W[i] = 0;
    *sweeps = 0;
    for (int t = 1;; t++) {
        std::vector<uint16_t> next = W;
        bool changed = false;
        for (size_t i = 0; i < sp.N(); i++) {
            if (W[i] != UINT16_MAX) continue;
            const State s = sp.state(i);
            const uint8_t pl = pac_legal(m, s.pac);
            const uint8_t l0 = ghost_legal(m, s.ghost[0]), l1 = ghost_legal(m, s.ghost[1]);
            bool forced = true;
            for (int o = 0; o < 5 && forced; o++) {
                if (!(pl >> o & 1)) continue;
                bool reply = false;
                for (int d0 = 0; d0 < 4 && !reply; d0++) {
                    if (!(l0 >> d0 & 1)) continue;
                    for (int d1 = 0; d1 < 4 && !reply; d1++) {
                        if (!(l1 >> d1 & 1)) continue;
                        const int ga[4] = {d0, d1, 0, 0};
                        const StepResult r = step(m, s, o, ga, 1000000);
                        reply = r.captured || W[sp.idx(r.next)] < t;
                    }
                }
                forced = reply;
            }
            if (forced) {
                next[i] = static_cast<uint16_t>(t);
                changed = true;
            }
        }
        if (!changed) break;
        *sweeps = t;
        W.swap(next);
    }
    return W;
}

StartSet all_states(const Maze& m) {
    StartSet ss;
    ss.map_name = m.name();
    ss.map_sha256 = m.file_sha256();
    ss.k = 2;
    const Space sp(m);
    for (size_t i = 0; i < sp.N(); i++) {
        const State s = sp.state(i);
        if (Space::terminal(s)) continue;
        ss.ids.push_back(static_cast<int>(ss.starts.size()));
        ss.starts.push_back(s);
    }
    return ss;
}

} // namespace

PM_TEST(exact_wrap_forced_table_matches_brute_force) {
    const Maze m = test::wrap::tiny_wrap_maze();
    REQUIRE(m.wraps());
    REQUIRE(m.n() == 23);
    int sweeps = 0;
    const std::vector<uint16_t> B = brute_forced_table(m, &sweeps);
    const ForcedTable t1 = ForcedTable::build(m, 1);
    const ForcedTable t2 = ForcedTable::build(m, 2);
    CHECK_EQ(t1.hash(), t2.hash());
    CHECK_EQ(t1.sweeps(), sweeps);
    long mismatches = 0, forced = 0;
    for (size_t i = 0; i < B.size(); i++) {
        mismatches += t1.data()[i] != B[i];
        forced += B[i] != UINT16_MAX && B[i] > 0;
    }
    CHECK_EQ(mismatches, 0L);
    CHECK(forced > 0);
    std::fprintf(stderr, "  tiny_wrap: n %d, sweeps %d, forced non-terminal states %ld of %zu\n",
                 m.n(), sweeps, forced, B.size());

    // Shifting the tiny map by (+2, +2) moves its 5 x 5 block off the grid edges: the bordered
    // copy is the same graph without any wrap edge. Distances and the forced table must agree
    // under the cell bijection, which checks the wrap edges against ordinary edges.
    const Maze shifted = [&] {
        std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
        for (int c = 0; c < m.n(); c++)
            g[(m.row(c) + 2) % 20][(m.col(c) + 2) % 29] = '0';
        return test::wrap::maze_from_grid(g, "tiny_shifted");
    }();
    REQUIRE(!shifted.wraps());
    REQUIRE(shifted.n() == m.n());
    std::vector<int> f(m.n());
    for (int c = 0; c < m.n(); c++) {
        f[c] = shifted.cell_of((m.row(c) + 2) % 20, (m.col(c) + 2) % 29);
        REQUIRE(f[c] >= 0);
    }
    const ForcedTable ts = ForcedTable::build(shifted, 2);
    CHECK_EQ(ts.sweeps(), t1.sweeps());
    long iso_bad = 0;
    for (int p = 0; p < m.n(); p++)
        for (int a = 0; a < m.n(); a++) {
            iso_bad += m.dist(p, a) != shifted.dist(f[p], f[a]);
            for (int b = 0; b < m.n(); b++)
                iso_bad += t1.at(p, a, b) != ts.at(f[p], f[a], f[b]);
        }
    CHECK_EQ(iso_bad, 0L);

    // P5 is consistent with the table: on a forced state the best option time equals W.
    const Space sp(m);
    long checked = 0;
    for (size_t i = 0; i < sp.N(); i++) {
        const State s = sp.state(i);
        if (Space::terminal(s)) continue;
        const uint8_t pl = pac_legal(m, s.pac);
        int best = -1;
        for (int o = 0; o < 5; o++)
            if (pl >> o & 1)
                best = std::max(best, p5_option_time(m, t1, s.pac, s.ghost[0], s.ghost[1],
                                                     m.neighbor(s.pac, o)));
        const uint16_t w = t1.at(s.pac, s.ghost[0], s.ghost[1]);
        if (w == ForcedTable::kNotForced) {
            CHECK_EQ(best, kP5Inf);
        } else {
            CHECK_EQ(best, static_cast<int>(w));
        }
        CHECK(p5_support(m, t1, s) != 0);
        checked++;
    }
    CHECK(checked > 0);
}

PM_TEST(exact_wrap_eval_matches_brute_force) {
    const Maze m = test::wrap::tiny_wrap_maze();
    const auto table = std::make_shared<const ForcedTable>(ForcedTable::build(m, 2));
    const StartSet all = all_states(m);
    const Space sp(m);
    const int H = 10;
    struct Case {
        const char* pac;
        const char* ghosts;
    };
    for (const Case cs : {Case{"P5", "G2"}, Case{"P2", "G1:0.2"}, Case{"P5eta:0.3", "G5:0.2"}}) {
        const PacmanModel pac = make_pacman_model(cs.pac, m, table);
        const GhostModel gm = make_ghost_model(cs.ghosts, m);
        ExactOptions opt;
        opt.H = H;
        opt.threads = 2;
        opt.starts = &all;
        const ValueCurves vc = evaluate_policy(m, pac, gm, opt);
        std::vector<double> V(sp.N()), NV(sp.N());
        for (size_t i = 0; i < sp.N(); i++)
            V[i] = Space::terminal(sp.state(i)) ? 1.0 : 0.0;
        double maxdiff = 0;
        for (int h = 1; h <= H; h++) {
            for (size_t i = 0; i < sp.N(); i++) {
                const State s = sp.state(i);
                if (Space::terminal(s)) {
                    NV[i] = 1.0;
                    continue;
                }
                // Pac-Man distribution: uniform over the support, mixed with eta-uniform.
                std::array<double, 5> pd{};
                const uint8_t legal = pac_legal(m, s.pac), sup = pac.support(s);
                for (int d = 0; d < 5; d++) {
                    if (!(legal >> d & 1)) continue;
                    if (sup >> d & 1) pd[d] += (1.0 - pac.eta) / __builtin_popcount(sup);
                    pd[d] += pac.eta / __builtin_popcount(legal);
                }
                std::vector<JointProb> jd = gm.base(s);
                if (gm.eps > 0) jd = epsilon_distribution(jd, gm.eps, m, s);
                double v = 0;
                for (const JointProb& j : jd) {
                    const int ga[4] = {joint_action(j.joint, 0), joint_action(j.joint, 1), 0, 0};
                    for (int d = 0; d < 5; d++) {
                        if (pd[d] == 0) continue;
                        const StepResult r = step(m, s, d, ga, 1000000);
                        v += j.p * pd[d] * (r.captured ? 1.0 : V[sp.idx(r.next)]);
                    }
                }
                NV[i] = v;
            }
            std::swap(V, NV);
            for (size_t k = 0; k < all.starts.size(); k++)
                maxdiff =
                    std::max(maxdiff, std::fabs(vc.start_values[h][k] - V[sp.idx(all.starts[k])]));
        }
        CHECK(maxdiff < 1e-12);
        std::fprintf(stderr, "  tiny_wrap %s vs %s: max |exact - brute| = %.3g\n", cs.pac,
                     cs.ghosts, maxdiff);
    }
}
