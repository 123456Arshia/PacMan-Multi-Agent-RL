// Potential-based reward shaping (src/rl/shaping.hpp, build_batch, trainer keys shaping_coef and
// shaping_potential): potential values on hand maps (bordered corridor, wrap-around ring, tiny
// torus), the n-step shaped return of hand-built windows equals the telescoped formula (windows
// ending at CAPTURE, at TIMEOUT, at the newest entry, and full windows; every arm's targets),
// multi-map batches shape every row with its own map's distances and diameter (wrap + bordered),
// shaping_coef = 0 is bit-identical to the unshaped batch and learner, config parsing and the
// divergence bounds, and a short trainer run whose replay and logs keep the true reward.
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
#include <limits>
#include <string>
#include <vector>

// LibTorch defines a fatal CHECK macro; the harness macros must win.
#undef CHECK
#include "harness.hpp"

using namespace pm;
namespace fs = std::filesystem;

namespace {

// Bordered corridor: row 1, columns 1..len are free (n = len, diameter len - 1).
Maze corridor_maze(int len) {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 1; c <= len; c++)
        g[1][static_cast<size_t>(c)] = '0';
    g[1][1] = 'p';
    return test::wrap::maze_from_grid(g, "corridor");
}

// Borderless ring: row 1 spans the full width, joined by the horizontal wrap edge (1,0)-(1,28):
// 29 cells, diameter 14.
Maze ring_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 0; c < Maze::kCols; c++)
        g[1][static_cast<size_t>(c)] = '0';
    g[1][0] = 'p';
    return test::wrap::maze_from_grid(g, "ring");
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
        Stream st(stream_key("test-rl-shaping", seed, e));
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

LearnerConfig make_cfg(Arm arm, int k, int H, int nstep, double coef) {
    LearnerConfig c;
    c.arm = arm;
    c.k = k;
    c.H = H;
    c.gamma = 0.99;
    c.lr = 1e-3;
    c.nstep = nstep;
    c.shaping_coef = coef;
    c.seed = 5;
    c.threads = 1;
    return c;
}

bool same_params(const torch::nn::Module& a, const torch::nn::Module& b) {
    const auto pa = a.parameters(), pb = b.parameters();
    if (pa.size() != pb.size()) return false;
    for (size_t i = 0; i < pa.size(); i++)
        if (!torch::equal(pa[i], pb[i])) return false;
    return true;
}

template <class F> bool throws_invalid(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// (1) Potential values

PM_TEST(rl_shaping_potential_values) {
    CHECK_EQ(std::string(shaping_potential_name(parse_shaping_potential("bfs"))),
             std::string("bfs"));
    CHECK(throws_invalid([] { parse_shaping_potential("voronoi"); }));
    CHECK(throws_invalid([] { parse_shaping_potential(""); }));

    // Bordered corridor of 10 cells: diameter 9, d = column difference.
    const Maze cor = corridor_maze(10);
    REQUIRE(cor.n() == 10);
    CHECK_EQ(cor.diameter(), 9);
    CHECK(!cor.wraps());
    const double c = 0.5;
    // k = 2, ghosts at distance 4 and 9: Phi = -c (4 + 9) / (2 * 9).
    const State s2 = make_state(cor, 1, 1, {{1, 5}, {1, 10}});
    CHECK_NEAR(shaping_potential(cor, s2, c), -c * 13.0 / 18.0, 1e-15);
    // k = 1 at the diameter: Phi = -c exactly; ghost on Pac-Man: 0.
    CHECK_EQ(shaping_potential(cor, make_state(cor, 1, 1, {{1, 10}}), c), -c);
    CHECK_EQ(shaping_potential(cor, make_state(cor, 1, 4, {{1, 4}}), c), 0.0);
    // The time step does not enter the potential.
    CHECK_EQ(shaping_potential(cor, make_state(cor, 1, 1, {{1, 5}, {1, 10}}, 37), c),
             shaping_potential(cor, s2, c));
    // Linear in c; exactly 0 for c = 0.
    CHECK_NEAR(shaping_potential(cor, s2, 2.0), 4.0 * shaping_potential(cor, s2, 0.5), 1e-15);
    CHECK_EQ(shaping_potential(cor, s2, 0.0), 0.0);

    // Wrap-around ring of 29 cells: (1,0) and (1,28) are neighbours across the border, so the BFS
    // distance is the shorter way round (diameter 14), not the column difference.
    const Maze ring = ring_maze();
    REQUIRE(ring.n() == 29);
    CHECK(ring.wraps_horizontal());
    CHECK_EQ(ring.diameter(), 14);
    CHECK_EQ(static_cast<int>(ring.dist(ring.cell_of(1, 0), ring.cell_of(1, 28))), 1);
    CHECK_EQ(static_cast<int>(ring.dist(ring.cell_of(1, 0), ring.cell_of(1, 15))), 14);
    CHECK_NEAR(shaping_potential(ring, make_state(ring, 1, 0, {{1, 28}}), 1.0), -1.0 / 14.0,
               1e-15);
    CHECK_NEAR(shaping_potential(ring, make_state(ring, 1, 0, {{1, 28}, {1, 14}}), 1.0),
               -15.0 / 28.0, 1e-15);
    CHECK_NEAR(shaping_potential(ring, make_state(ring, 1, 2, {{1, 25}, {1, 27}}), 0.3),
               -0.3 * (6.0 + 4.0) / 28.0, 1e-15);

    // Tiny torus (tests/test_sim_wrap_maps.hpp): every (Pac-Man, ghost, ghost) triple has
    // Phi = -c (d0 + d1) / (2 D) in [-c, 0], with -c exactly at the diameter.
    const Maze tw = test::wrap::tiny_wrap_maze();
    const int D = tw.diameter();
    REQUIRE(D > 0);
    int at_min = 0;
    for (int p = 0; p < tw.n(); p++)
        for (int a = 0; a < tw.n(); a++)
            for (int b = 0; b < tw.n(); b++) {
                State s;
                s.k = 2;
                s.pac = p;
                s.ghost[0] = a;
                s.ghost[1] = b;
                const double phi = shaping_potential(tw, s, c);
                const double want = -c * (tw.dist(a, p) + tw.dist(b, p)) / (2.0 * D);
                if (phi != want) CHECK_EQ(phi, want);
                CHECK(phi >= -c && phi <= 0.0);
                at_min += phi == -c;
            }
    CHECK(at_min > 0);
}

// ---------------------------------------------------------------------------------------------
// (2) Shaped n-step return of hand-built windows

PM_TEST(rl_shaping_nstep_window_telescopes) {
    // Corridor of 20 cells (diameter 19), k = 2, H = 8, Pac-Man stays at column 1.
    //   Episode A (entries 0..5): ghost 0 walks left from column 7 and captures at entry 5;
    //            ghost 1 oscillates at the far end.
    //   Episode B (entries 6..13): ghost 0 oscillates between columns 10 and 11, ghost 1 at the
    //            far end; TIMEOUT at entry 13 (t + 1 = H).
    //   Episode C (entries 14..15): two ordinary steps, the newest entry has no successor yet.
    const Maze m = corridor_maze(20);
    const int H = 8, k = 2;
    const double gamma = 0.99, c = 0.7;
    Replay r(64, k);
    auto play = [&](State s, std::function<void(int, int*)> moves, int steps) {
        for (int i = 0; i < steps; i++) {
            int ga[4] = {0, 0, 0, 0};
            moves(i, ga);
            const StepResult sr = step(m, s, STAY, ga, H);
            r.push(s, ga, sr.reward, sr.next, sr.done, sr.type);
            if (sr.done) return sr;
            s = sr.next;
        }
        return StepResult{};
    };
    const StepResult endA = play(
        make_state(m, 1, 1, {{1, 7}, {1, 20}}),
        [](int i, int* ga) {
            ga[0] = LEFT;
            ga[1] = i % 2 == 0 ? LEFT : RIGHT;
        },
        100);
    CHECK(endA.captured);
    REQUIRE(r.size() == 6);
    const StepResult endB = play(
        make_state(m, 1, 1, {{1, 10}, {1, 20}}),
        [](int i, int* ga) {
            ga[0] = i % 2 == 0 ? RIGHT : LEFT;
            ga[1] = i % 2 == 0 ? LEFT : RIGHT;
        },
        100);
    CHECK(endB.timeout);
    REQUIRE(r.size() == 14);
    play(
        make_state(m, 1, 1, {{1, 12}, {1, 20}}),
        [](int, int* ga) {
            ga[0] = LEFT;
            ga[1] = LEFT;
        },
        2);
    REQUIRE(r.size() == 16);
    CHECK(r.capture_type(5) != CaptureType::None && r.done(5));
    CHECK(r.capture_type(13) == CaptureType::None && r.done(13));

    std::vector<int64_t> idx(16);
    for (int64_t i = 0; i < 16; i++)
        idx[static_cast<size_t>(i)] = i;
    auto phi = [&](const State& s) { return shaping_potential(m, s, c); };

    for (int n : {1, 3, 5}) {
        const JointBatch plain = build_batch(m, r, idx, H, NStep{n, gamma});
        const JointBatch jb = build_batch(m, r, idx, H, NStep{n, gamma, c});
        CHECK_EQ(jb.shaping_coef, c);
        REQUIRE(jb.shaping.defined());
        int ends_capture = 0, ends_timeout = 0, ends_newest = 0, full = 0;
        for (int64_t i = 0; i < 16; i++) {
            // Walk the window from the stored entries: per-step shaped rewards
            // r'_j = r_j + gamma (d_j ? 0 : Phi(s_{j+1})) - Phi(s_j), summed with gamma^j.
            double R = 0.0, gp = 1.0, Rsum = 0.0;
            int64_t j = i;
            int mstep = 0;
            bool d = false;
            while (true) {
                const double rj = r.reward(j);
                const bool dj = r.done(j);
                const double rjs =
                    rj + gamma * (dj ? 0.0 : phi(r.next_state(j))) - phi(r.state(j));
                R += gp * rj;
                Rsum += gp * rjs;
                gp *= gamma;
                mstep++;
                d = dj;
                if (dj || mstep == n || j == 15) break;
                j++;
            }
            const double phi0 = phi(r.state(i));
            const double phim = d ? 0.0 : phi(r.next_state(j));
            const double tele = R + gp * phim - phi0; // the telescoped formula
            CHECK_NEAR(Rsum, tele, 1e-12);
            const float got = jb.reward[i].item<float>();
            CHECK_NEAR(got, Rsum, 1e-6);
            CHECK_EQ(got, static_cast<float>(shaped_return(R, gp, d, phi0, phim)));
            CHECK_NEAR(jb.shaping[i].item<float>(), tele - R, 1e-6);
            CHECK_NEAR(jb.reward[i].item<float>() - plain.reward[i].item<float>(), tele - R, 1e-6);
            // The window itself does not depend on shaping.
            CHECK_EQ(jb.done[i].item<bool>(), d);
            if (n > 1) CHECK_EQ(jb.steps[i].item<int64_t>(), static_cast<int64_t>(mstep));
            if (d && r.capture_type(j) != CaptureType::None) {
                // Ends at CAPTURE: R' = gamma^{m-1} * 1 - Phi(s_0) (no bootstrap, Phi(s_m) = 0).
                CHECK_NEAR(got, std::pow(gamma, mstep - 1) - phi0, 1e-6);
                ends_capture++;
            } else if (d) {
                // Ends at TIMEOUT: every reward is 0, so R' = -Phi(s_0) > 0.
                CHECK_EQ(got, static_cast<float>(-phi0));
                CHECK(got > 0.0f);
                ends_timeout++;
            } else if (j == 15 && mstep < n) {
                ends_newest++;
            } else {
                full++;
            }
        }
        CHECK(ends_capture >= 1);
        CHECK(ends_timeout >= 1);
        if (n > 1) CHECK(ends_newest >= 1);
        CHECK(full >= 1);
        CHECK(torch::equal(jb.next_obs.planes, plain.next_obs.planes));
        CHECK(torch::equal(jb.done, plain.done));
        if (n > 1) CHECK(torch::equal(jb.discount, plain.discount));
    }

    // Concrete numbers for n = 3 at the capture: entry 3's window is entries 3, 4, 5 (capture at
    // entry 5): R' = gamma^2 - Phi(s_3), ghost 0 at column 4 (d = 3), ghost 1 at column 20 or 19.
    {
        const JointBatch jb = build_batch(m, r, idx, H, NStep{3, gamma, c});
        const State s3 = r.state(3);
        CHECK_EQ(m.col(s3.ghost[0]), 4);
        const double d1 = m.dist(s3.ghost[1], s3.pac);
        const double phi3 = -c * (3.0 + d1) / (2.0 * 19.0);
        CHECK_NEAR(jb.reward[3].item<float>(), gamma * gamma - phi3, 1e-6);
        CHECK_EQ(jb.steps[3].item<int64_t>(), int64_t{3});
    }

    // Every arm uses the shaped return exactly where it used R: y = R' + gamma^m where(done, 0,
    // next) per ghost (IQL) or with the summed next values (VDN); terminal rows have y = R'.
    for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
        Learner l(make_cfg(arm, k, H, 3, c));
        const JointBatch jb = build_batch(m, r, idx, H, l.nstep_options());
        CHECK_EQ(jb.shaping_coef, c);
        UpdateDebug dbg;
        l.update(jb, &dbg);
        for (int64_t b = 0; b < 16; b++) {
            const float R = jb.reward[b].item<float>();
            const float g = jb.discount[b].item<float>();
            const bool d = jb.done[b].item<bool>();
            if (arm == Arm::VDN) {
                const float y = dbg.target[b].item<float>();
                if (d)
                    CHECK_EQ(y, R);
                else
                    CHECK_NEAR(y, R + g * dbg.next_value[b].sum().item<float>(), 1e-6);
            } else {
                for (int i = 0; i < k; i++) {
                    const float y = dbg.target[b][i].item<float>();
                    if (d)
                        CHECK_EQ(y, R);
                    else
                        CHECK_NEAR(y, R + g * dbg.next_value[b][i].item<float>(), 1e-6);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// (3) shaping_coef = 0 is the unshaped learner, bit for bit

PM_TEST(rl_shaping_coef0_bit_identical) {
    const Maze a = Maze::load(test::data_path("maps/loops_a.txt"));
    const Maze b = Maze::load(test::data_path("maps/branch_a.txt"));
    const std::vector<const Maze*> mazes{&a, &b};
    const int H = 20, k = 2;
    Replay r(2000, k);
    fill_episodes(mazes, r, 2000, H, 3);
    for (int n : {1, 3}) {
        for (int u = 0; u < 4; u++) {
            Stream st(stream_key("replay-sample", 9, static_cast<uint64_t>(u)));
            const auto idx = r.sample(64, st);
            const JointBatch j0 = build_batch(mazes, r, idx, H, NStep{n, 0.99});
            const JointBatch jz = build_batch(mazes, r, idx, H, NStep{n, 0.99, 0.0});
            CHECK(!jz.shaping.defined());
            CHECK_EQ(jz.shaping_coef, 0.0);
            CHECK(torch::equal(j0.reward, jz.reward));
            CHECK(torch::equal(j0.done, jz.done));
            CHECK(torch::equal(j0.next_obs.planes, jz.next_obs.planes));
            if (n > 1) CHECK(torch::equal(j0.discount, jz.discount));
            // A positive coefficient changes only the reward, by the shaping term.
            const JointBatch js = build_batch(mazes, r, idx, H, NStep{n, 0.99, 0.25});
            CHECK(!torch::equal(js.reward, j0.reward));
            CHECK(torch::equal(js.done, j0.done));
            CHECK(torch::equal(js.next_obs.planes, j0.next_obs.planes));
            CHECK(torch::equal(js.obs.planes, j0.obs.planes));
            CHECK(torch::allclose(js.reward - js.shaping, j0.reward, 0.0, 1e-6));
            CHECK(js.shaping.abs().max().item<float>() <= 0.25f + 1e-6f);
        }
        // Learners with an explicit shaping_coef = 0 and with the default give identical targets,
        // losses and parameters over 10 updates, in every arm.
        for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
            LearnerConfig dc = make_cfg(arm, k, H, n, 0.0);
            LearnerConfig plain;
            plain.arm = dc.arm;
            plain.k = dc.k;
            plain.H = dc.H;
            plain.gamma = dc.gamma;
            plain.lr = dc.lr;
            plain.nstep = dc.nstep;
            plain.seed = dc.seed;
            plain.threads = dc.threads;
            Learner l0(plain), lz(dc);
            for (int u = 0; u < 10; u++) {
                Stream st(stream_key("replay-sample", 4, static_cast<uint64_t>(u)));
                const auto idx = r.sample(64, st);
                UpdateDebug d0, dz;
                l0.update(build_batch(mazes, r, idx, H, NStep{n, 0.99}), &d0);
                lz.update(build_batch(mazes, r, idx, H, lz.nstep_options()), &dz);
                CHECK(torch::equal(d0.target, dz.target));
                CHECK(torch::equal(d0.loss, dz.loss));
                if (u == 4) {
                    l0.sync_target();
                    lz.sync_target();
                }
            }
            for (int i = 0; i < l0.num_networks(); i++)
                CHECK(same_params(*l0.online(i), *lz.online(i)));
        }
    }
    // A batch built with another coefficient than the learner's is refused.
    Learner l0(make_cfg(Arm::VDN, k, H, 3, 0.0)), l5(make_cfg(Arm::VDN, k, H, 3, 0.5));
    const std::vector<int64_t> idx{0, 1, 2, 3};
    CHECK(throws_invalid([&] { l0.update(build_batch(mazes, r, idx, H, NStep{3, 0.99, 0.5})); }));
    CHECK(throws_invalid([&] { l5.update(build_batch(mazes, r, idx, H, NStep{3, 0.99})); }));
    CHECK_EQ(l0.updates() + l5.updates(), int64_t{0});
    // n = 1: a shaped batch records the gamma its shaping term used, and a learner whose bootstrap
    // gamma differs refuses it (the term would not telescope); an unshaped one-step batch keeps
    // gamma = 0 as before.
    CHECK_EQ(build_batch(mazes, r, idx, H, NStep{1, 0.99}).gamma, 0.0);
    CHECK_EQ(build_batch(mazes, r, idx, H, NStep{1, 0.99, 0.0}).gamma, 0.0);
    CHECK_EQ(build_batch(mazes, r, idx, H, NStep{1, 0.9, 0.5}).gamma, 0.9);
    Learner l1(make_cfg(Arm::VDN, k, H, 1, 0.5));
    CHECK(throws_invalid([&] { l1.update(build_batch(mazes, r, idx, H, NStep{1, 0.9, 0.5})); }));
    CHECK_EQ(l1.updates(), int64_t{0});
    l1.update(build_batch(mazes, r, idx, H, l1.nstep_options()));
    CHECK_EQ(l1.updates(), int64_t{1});
    CHECK(throws_invalid([&] { build_batch(mazes, r, idx, H, NStep{3, 0.99, -0.1}); }));
    CHECK(throws_invalid([&] { Learner bad(make_cfg(Arm::VDN, k, H, 3, -1.0)); }));
}

// ---------------------------------------------------------------------------------------------
// (2b) Multi-map batches: every row is shaped with its own map's distances and diameter

PM_TEST(rl_shaping_multimap_row_potential) {
    // A borderless wrap map (281 cells) first and a bordered map (144 cells) second, so that
    // evaluating Phi on mazes.front() for a row of the second map would still read valid cells
    // but give other distances and another diameter.
    const Maze w = test::wrap::grid_wrap_maze();
    const Maze a = Maze::load(test::data_path("maps/loops_a.txt"));
    REQUIRE(w.n() > a.n());
    CHECK(w.diameter() != a.diameter());
    const std::vector<const Maze*> mazes{&w, &a};
    const int H = 20, k = 2;
    const double gamma = 0.99, c = 0.6;
    Replay r(3000, k);
    fill_episodes(mazes, r, 3000, H, 17);
    const int64_t cap = r.capacity();
    const int64_t newest = (r.pushed() - 1) % cap;

    for (int n : {1, 3}) {
        std::vector<int64_t> idx;
        for (int64_t i = 0; i < r.size(); i += 7)
            idx.push_back(i);
        const JointBatch plain = build_batch(mazes, r, idx, H, NStep{n, gamma});
        const JointBatch jb = build_batch(mazes, r, idx, H, NStep{n, gamma, c});
        REQUIRE(jb.shaping.defined());
        int rows_map[2] = {0, 0};
        int discriminating = 0; // rows of map 1 whose Phi(s_0) on map 0 would differ
        for (size_t b = 0; b < idx.size(); b++) {
            const int64_t i = idx[b];
            const size_t mi = r.at(i).map;
            REQUIRE(mi < mazes.size());
            const Maze& m = *mazes[mi];
            rows_map[mi]++;
            // Walk the window independently (same summation order as build_batch).
            int64_t last = i;
            double R = r.reward(i), gp = gamma;
            bool d = r.done(i);
            int mstep = 1;
            while (mstep < n && !d && last != newest) {
                last = (last + 1) % cap;
                CHECK_EQ(static_cast<size_t>(r.at(last).map), mi);
                R += gp * r.reward(last);
                gp *= gamma;
                d = r.done(last);
                mstep++;
            }
            // Phi from first principles on the row's own map: -c * sum_i d(g_i, p) / (k D(map)).
            auto phi_ref = [&](const Maze& mz, const State& s) {
                double sum = 0.0;
                for (int g = 0; g < s.k; g++)
                    sum += mz.dist(s.ghost[g], s.pac);
                return -c * sum / (static_cast<double>(s.k) * mz.diameter());
            };
            const State s0 = r.state(i);
            const double phi0 = phi_ref(m, s0);
            const double phim = d ? 0.0 : phi_ref(m, r.next_state(last));
            CHECK_NEAR(phi0, shaping_potential(m, s0, c), 1e-12);
            const double Rs = shaped_return(R, gp, d, phi0, phim);
            CHECK_NEAR(jb.reward[static_cast<int64_t>(b)].item<float>(), Rs, 1e-6);
            CHECK_NEAR(jb.shaping[static_cast<int64_t>(b)].item<float>(), Rs - R, 1e-6);
            CHECK_EQ(plain.reward[static_cast<int64_t>(b)].item<float>(), static_cast<float>(R));
            if (mi == 1 && std::abs(phi_ref(w, s0) - phi0) > 1e-3) discriminating++;
        }
        CHECK(rows_map[0] >= 20);
        CHECK(rows_map[1] >= 20);
        // The check above is sensitive to evaluating Phi on the wrong map.
        CHECK(discriminating >= 10);
    }
}

// ---------------------------------------------------------------------------------------------
// (4) Configuration and divergence bounds

PM_TEST(rl_shaping_config_parsing) {
    const TrainConfig def;
    CHECK_EQ(def.shaping_coef, 0.0);
    CHECK_EQ(def.shaping_potential, std::string("bfs"));
    const TrainConfig e3 =
        train_config_from(load_key_values(test::data_path("configs/e3_template.cfg")));
    CHECK_EQ(e3.shaping_coef, 0.0);
    // The canonical text always records both keys (run.txt "# config") and round-trips.
    const std::string t0 = train_config_text(e3);
    CHECK(t0.find("\nshaping_coef=0\n") != std::string::npos);
    CHECK(t0.find("\nshaping_potential=bfs\n") != std::string::npos);
    const TrainConfig on =
        train_config_from(parse_key_values("shaping_coef=0.5\nshaping_potential=bfs\n"));
    CHECK_EQ(on.shaping_coef, 0.5);
    CHECK_EQ(on.shaping_potential, std::string("bfs"));
    const std::string t1 = train_config_text(on);
    CHECK(t1.find("\nshaping_coef=0.5\n") != std::string::npos);
    CHECK_EQ(train_config_text(train_config_from(parse_key_values(t1))), t1);
    for (const char* bad :
         {"shaping_potential=voronoi\n", "shaping_potential=BFS\n", "shaping_potential=\n",
          "shaping_coef=-0.1\n", "shaping_coef=-1e-300\n", "shaping_coef=nan\n",
          "shaping_coef=inf\n", "shaping_coef=x\n"})
        CHECK(throws_invalid([&] { train_config_from(parse_key_values(bad)); }));
    CHECK_EQ(train_config_from(parse_key_values("shaping_coef=0\n")).shaping_coef, 0.0);

    // Divergence bounds: unchanged without shaping, upper bounds widened by shaping_coef with it.
    auto stats = [](double lo, double hi) {
        UpdateStats st;
        st.loss = 0.01;
        st.fitted_min = lo;
        st.fitted_max = hi;
        st.fitted_mean = 0.5 * (lo + hi);
        return st;
    };
    CHECK_EQ(div_hi_effective(e3), e3.div_hi);
    CHECK_EQ(div_hard_hi_effective(e3), e3.div_hard);
    TrainConfig sh = e3;
    sh.shaping_coef = 0.5;
    CHECK_EQ(div_hi_effective(sh), 2.5);
    CHECK_EQ(div_hard_hi_effective(sh), 10.5);
    CHECK(diverged(stats(0.0, 2.4), e3));
    CHECK(!diverged(stats(0.0, 2.4), sh));
    CHECK(diverged(stats(0.0, 2.6), sh));
    CHECK(diverged(stats(-1.01, 1.0), sh)); // the lower bound does not move
    int64_t streak = 0;
    CHECK(divergence_stop(stats(0.0, 10.3), e3, streak));
    streak = 0;
    CHECK(!divergence_stop(stats(0.0, 10.3), sh, streak));
    CHECK(divergence_stop(stats(0.0, 10.6), sh, streak));
    CHECK(divergence_stop(stats(-10.1, 0.0), sh, streak));
}

// ---------------------------------------------------------------------------------------------
// Trainer: shaped targets, true-reward replay and logs, run.txt records

PM_TEST(rl_shaping_train_short_run) {
    const fs::path out = fs::temp_directory_path() / "pm_test_rl_shaping" / "run";
    fs::remove_all(out);
    KeyValues kv = load_key_values(test::data_path("configs/smoke.cfg"));
    apply_overrides(kv, {"opponent=P3", "steps=900", "warmup=500", "val_every=0", "log_every=300",
                         "shaping_coef=0.5", "shaping_potential=bfs", "out_dir=" + out.string()});
    const TrainConfig cfg = train_config_from(kv);
    const Maze m = Maze::load(test::data_path("maps/loops_a.txt"));
    int batches = 0, shaped_rows = 0;
    bool true_rewards = true, rebuilt_equal = true;
    TrainHooks hooks;
    hooks.on_batch = [&](const Replay& rp, const std::vector<int64_t>& idx, const JointBatch& jb,
                         const std::vector<const Maze*>& mazes) {
        batches++;
        for (int64_t i : idx)
            true_rewards = true_rewards && (rp.reward(i) == 0.0 || rp.reward(i) == 1.0) &&
                           (rp.reward(i) == 1.0) == (rp.capture_type(i) != CaptureType::None);
        const JointBatch again = build_batch(mazes, rp, idx, cfg.H, NStep{3, 0.99, 0.5});
        rebuilt_equal = rebuilt_equal && jb.shaping_coef == 0.5 && jb.shaping.defined() &&
                        torch::equal(jb.reward, again.reward);
        shaped_rows += (jb.shaping.abs() > 0).sum().item<int>();
    };
    const TrainResult res = train(cfg, PM_SOURCE_DIR, false, false, &hooks);
    CHECK_EQ(res.status, std::string("OK"));
    CHECK_EQ(batches, (900 - 500) / 4);
    CHECK(true_rewards);
    CHECK(rebuilt_equal);
    CHECK(shaped_rows > 0);
    // Captures in the log are the true captures: the replay (never overwritten here) holds one
    // capture entry per captured episode.
    const std::string log = read_file((out / "train_log.csv").string());
    const std::string last = log.substr(log.rfind('\n', log.size() - 2) + 1);
    CHECK(last.rfind("900,", 0) == 0);
    const std::string run = read_file((out / "run.txt").string());
    CHECK(run.find("\nshaping_coef=0.5\n") != std::string::npos);
    CHECK(run.find("\nshaping_potential=bfs\n") != std::string::npos);
    CHECK(run.find("shaping_divergence_bounds=[-1, 2.5] hard [-10, 10.5]") != std::string::npos);
    CHECK(run.find("shaping_diameter 0=" + std::to_string(m.diameter())) != std::string::npos);
    CHECK(run.find("training_captures=" + std::to_string(res.captures) + "\n") !=
          std::string::npos);
    // replay_captures of the last row equals the trainer's true capture count.
    std::vector<std::string> cols;
    {
        std::string cell;
        for (char ch : last) {
            if (ch == ',' || ch == '\n') {
                cols.push_back(cell);
                cell.clear();
            } else {
                cell += ch;
            }
        }
    }
    REQUIRE(cols.size() >= 13);
    CHECK_EQ(cols[12], std::to_string(res.captures));
}
