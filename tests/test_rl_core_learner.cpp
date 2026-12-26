// Network, learners and snapshots: parameter count, dueling mean over legal actions, legal action
// selection (branch_a dead ends), Double-DQN terminal targets, finite loss, k=1 equivalence of
// the three arms (one-step and n-step), n-step returns (windows, terminal cut, targets, n = 1
// bit-identical to the one-step learner), target sync and snapshot round trip.
#include "rl/learner.hpp"
#include "rl/net.hpp"
#include "rl/obs.hpp"
#include "rl/replay.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"

#include <torch/torch.h>

#include <cmath>
#include <filesystem>
#include <functional>
#include <limits>
#include <string>
#include <vector>

// LibTorch (c10/util/logging_is_not_google_glog.h) defines a fatal CHECK macro; the harness
// macros must win, so the harness is included last.
#undef CHECK
#include "harness.hpp"

using namespace pm;

namespace {

Maze load_map(const char* name) {
    return Maze::load(test::data_path(std::string("maps/") + name + ".txt"));
}

int legal_action(const Maze& m, int cell, Stream& rng) {
    const uint8_t mask = ghost_legal(m, cell);
    int dirs[4], n = 0;
    for (int a = 0; a < 4; a++)
        if ((mask >> a) & 1) dirs[n++] = a;
    return dirs[rng.uniform(static_cast<uint64_t>(n))];
}

int pac_action(const Maze& m, int cell, Stream& rng) {
    const uint8_t mask = pac_legal(m, cell);
    int dirs[5], n = 0;
    for (int a = 0; a < 5; a++)
        if ((mask >> a) & 1) dirs[n++] = a;
    return dirs[rng.uniform(static_cast<uint64_t>(n))];
}

// Fills a replay with `count` single-step transitions from random states (no distance
// constraint). About one entry in four is a forced capture (ghost 0 next to a staying Pac-Man
// steps onto it) and states with t = H-1 time out, so the buffer holds captures, timeouts and
// ordinary steps.
void fill_replay(const Maze& m, Replay& r, int count, int H, uint64_t seed) {
    Stream rng(stream_key("test-rl-fill", seed, 0));
    const int k = r.k();
    for (int i = 0; i < count; i++) {
        State s;
        s.k = k;
        s.pac = static_cast<int>(rng.uniform(static_cast<uint64_t>(m.n())));
        for (int j = 0; j < k; j++)
            s.ghost[j] = static_cast<int>(rng.uniform(static_cast<uint64_t>(m.n())));
        s.t = static_cast<int>(rng.uniform(static_cast<uint64_t>(H)));
        int a[4] = {0, 0, 0, 0};
        for (int j = 0; j < k; j++)
            a[j] = legal_action(m, s.ghost[j], rng);
        int pa = pac_action(m, s.pac, rng);
        if (rng.uniform(4) == 0) {
            // Ghost 0 next to Pac-Man, stepping onto it.
            const int d = legal_action(m, s.pac, rng);
            s.ghost[0] = m.neighbor(s.pac, d);
            a[0] = d ^ 1; // UP<->DOWN, LEFT<->RIGHT
            pa = STAY;
        }
        const StepResult sr = step(m, s, pa, a, H);
        r.push(s, a, sr.reward, sr.next, sr.done, sr.type);
    }
}

// Pushes `count` joint steps of whole episodes, as the trainer does: protocol-R starts, an
// epsilon-perturbed G2 chaser (eps 0.3) against P1, consecutive entries, done on CAPTURE and on
// TIMEOUT at t = H (the next episode starts at the next entry). Short H gives many timeouts.
void fill_episodes(const Maze& m, Replay& r, int64_t count, int H, uint64_t seed) {
    auto pac = make_scripted_pacman("P1");
    auto team = make_ghost_team("G2:0.3");
    const int k = r.k();
    int64_t pushed = 0;
    for (uint64_t e = 0; pushed < count; e++) {
        Stream st(stream_key("test-rl-episodes", seed, e));
        State s = sample_start(m, k, st);
        while (pushed < count) {
            const int pa = pac->act(m, s, st);
            int ga[4] = {0, 0, 0, 0};
            team->act(m, s, st, ga);
            const StepResult sr = step(m, s, pa, ga, H);
            r.push(s, ga, sr.reward, sr.next, sr.done, sr.type);
            pushed++;
            if (sr.done) break;
            s = sr.next;
        }
    }
}

LearnerConfig make_cfg(Arm arm, int k, uint64_t seed, double lr = 1e-3, double clip = 10.0,
                       int H = 20, int nstep = 1) {
    LearnerConfig c;
    c.nstep = nstep;
    c.arm = arm;
    c.k = k;
    c.H = H;
    c.gamma = 0.99;
    c.lr = lr;
    c.grad_clip = clip;
    c.seed = seed;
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

double max_rel_diff(const torch::Tensor& a, const torch::Tensor& b) {
    const auto d = (a.to(torch::kFloat64) - b.to(torch::kFloat64)).abs();
    const auto s = a.to(torch::kFloat64).abs().clamp_min(1e-12);
    return (d / s).max().item<double>();
}

std::string tmp_path(const std::string& name) {
    const auto dir = std::filesystem::temp_directory_path() / "pm_test_rl_core";
    std::filesystem::create_directories(dir);
    return (dir / name).string();
}

} // namespace

PM_TEST(rl_net_parameter_count) {
    torch::manual_seed(0);
    DuelingNet net;
    CHECK_EQ(count_parameters(*net), kNetParameters);
    CHECK_EQ(count_parameters(*net), static_cast<int64_t>(88213));
    CHECK_EQ(count_parameters(*net->conv1), static_cast<int64_t>(880));
    CHECK_EQ(count_parameters(*net->conv2), static_cast<int64_t>(4640));
    CHECK_EQ(count_parameters(*net->fc), static_cast<int64_t>(82368));
    CHECK_EQ(count_parameters(*net->value), static_cast<int64_t>(65));
    CHECK_EQ(count_parameters(*net->advantage), static_cast<int64_t>(260));
    for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
        Learner l(make_cfg(arm, 2, 1));
        CHECK_EQ(l.parameters_per_network(), kNetParameters);
        CHECK_EQ(l.total_parameters(),
                 arm == Arm::Independent ? 2 * kNetParameters : kNetParameters);
        CHECK_EQ(l.num_networks(), arm == Arm::Independent ? 2 : 1);
    }
    // Output shape.
    const auto q = net->forward(torch::zeros({3, 6, 20, 29}), torch::zeros({3, 6}),
                                torch::ones({3, 4}, torch::kBool));
    CHECK(q.sizes() == torch::IntArrayRef({3, 4}));
}

PM_TEST(rl_net_dueling_mean_over_legal_only) {
    torch::manual_seed(3);
    DuelingNet net;
    const int64_t N = 16;
    const auto planes = (torch::rand({N, 6, 20, 29}) < 0.2).to(torch::kFloat32);
    const auto ctx = torch::rand({N, 6});
    // Masks with 1, 2, 3 and 4 legal actions, in varied positions.
    auto legal = torch::zeros({N, 4}, torch::kBool);
    for (int64_t i = 0; i < N; i++)
        for (int a = 0; a < 4; a++)
            legal[i][a] = static_cast<bool>(((i + 1) >> a) & 1) || (i % 4 == a);
    torch::NoGradGuard ng;
    const auto q = net->forward(planes, ctx, legal);
    auto [v, a] = net->streams(planes, ctx);
    bool plain_mean_differs = false;
    for (int64_t i = 0; i < N; i++) {
        double sum_a = 0;
        int n = 0;
        for (int j = 0; j < 4; j++)
            if (legal[i][j].item<bool>()) {
                sum_a += a[i][j].item<double>();
                n++;
            }
        REQUIRE(n >= 1);
        const double mean_legal = sum_a / n;
        const double mean_all = a[i].mean().item<double>();
        if (n < 4 && std::fabs(mean_legal - mean_all) > 1e-4) plain_mean_differs = true;
        double sum_q_minus_v = 0;
        for (int j = 0; j < 4; j++) {
            const double expect = v[i][0].item<double>() + a[i][j].item<double>() - mean_legal;
            CHECK_NEAR(q[i][j].item<double>(), expect, 1e-5);
            CHECK(std::isfinite(q[i][j].item<double>())); // illegal entries are finite
            if (legal[i][j].item<bool>())
                sum_q_minus_v += q[i][j].item<double>() - v[i][0].item<double>();
        }
        // The advantages of the legal actions are centred.
        CHECK_NEAR(sum_q_minus_v, 0.0, 1e-5);
        if (n == 1) {
            for (int j = 0; j < 4; j++)
                if (legal[i][j].item<bool>())
                    CHECK_NEAR(q[i][j].item<double>(), v[i][0].item<double>(), 1e-6);
        }
    }
    // The test is only meaningful if the plain mean over all four actions would differ.
    CHECK(plain_mean_differs);
    // Changing an illegal action's mask bit changes the legal Q-values (mean is over legal only).
    auto legal2 = legal.clone();
    legal2[0] = torch::tensor({true, false, false, false});
    auto legal3 = legal2.clone();
    legal3[0][1] = true;
    const auto q2 = net->forward(planes, ctx, legal2), q3 = net->forward(planes, ctx, legal3);
    CHECK(q2[0][0].item<float>() != q3[0][0].item<float>());
}

PM_TEST(rl_act_returns_legal_actions) {
    for (const char* name : {"loops_a", "vendored", "branch_a", "arena_pillars"}) {
        const Maze m = load_map(name);
        for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
            Learner l(make_cfg(arm, 2, 11, 1e-3, 10.0, 100));
            Stream rng(stream_key("test-rl-act", 0, static_cast<uint64_t>(arm)));
            Stream explore(stream_key("explore", 0, 0));
            for (int i = 0; i < 150; i++) {
                State s;
                s.k = 2;
                s.t = static_cast<int>(rng.uniform(100));
                s.pac = static_cast<int>(rng.uniform(static_cast<uint64_t>(m.n())));
                for (int j = 0; j < 2; j++)
                    s.ghost[j] = static_cast<int>(rng.uniform(static_cast<uint64_t>(m.n())));
                const double eps = i % 3 == 0 ? 0.0 : (i % 3 == 1 ? 0.3 : 1.0);
                std::array<std::array<float, 4>, 4> q{};
                const auto a = l.act(m, s, eps, explore, &q);
                for (int j = 0; j < 2; j++) {
                    REQUIRE(a[j] >= 0 && a[j] < 4);
                    CHECK((ghost_legal(m, s.ghost[j]) >> a[j]) & 1);
                    if (eps == 0.0) {
                        // Greedy: the legal argmax, lowest index on ties.
                        CHECK_EQ(a[j], Learner::greedy(q[j].data(), ghost_legal(m, s.ghost[j])));
                        for (int b = 0; b < 4; b++)
                            if ((ghost_legal(m, s.ghost[j]) >> b) & 1) CHECK(q[j][a[j]] >= q[j][b]);
                    }
                }
                CHECK_EQ(a[2], -1);
                CHECK_EQ(a[3], -1);
            }
        }
    }
}

PM_TEST(rl_act_branch_a_dead_end_single_legal_move) {
    const Maze m = load_map("branch_a");
    int dead = 0;
    for (int c = 0; c < m.n(); c++) {
        const uint8_t mask = ghost_legal(m, c);
        if (__builtin_popcount(mask) != 1) continue;
        dead++;
        const int only = __builtin_ctz(mask);
        State s;
        s.k = 2;
        s.t = 10;
        s.pac = c == 0 ? 1 : 0;
        s.ghost[0] = c;
        s.ghost[1] = c; // both ghosts in the dead end
        for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
            Learner l(make_cfg(arm, 2, 5, 1e-3, 10.0, 100));
            Stream ex(stream_key("explore", 5, static_cast<uint64_t>(c)));
            for (double eps : {0.0, 0.5, 1.0}) {
                std::array<std::array<float, 4>, 4> q{};
                const auto a = l.act(m, s, eps, ex, &q);
                CHECK_EQ(a[0], only);
                CHECK_EQ(a[1], only);
                for (int j = 0; j < 2; j++)
                    for (int b = 0; b < 4; b++)
                        CHECK(std::isfinite(q[j][b]));
            }
        }
    }
    CHECK_EQ(dead, 23);
    // Single-legal mask in a batch update: next-state argmax must pick the only legal action.
    Replay r(64, 2);
    Stream rng(stream_key("test-rl-deadend", 0, 0));
    for (int c = 0; c < m.n() && r.size() < 64; c++) {
        if (__builtin_popcount(ghost_legal(m, c)) != 1) continue;
        // A ghost that steps INTO the dead end lands on a cell with a single legal move.
        const int out = __builtin_ctz(ghost_legal(m, c));
        const int prev = m.neighbor(c, out);
        State s;
        s.k = 2;
        s.t = 0;
        s.pac = prev == 0 ? 1 : 0;
        s.ghost[0] = prev;
        s.ghost[1] = prev;
        int a[2] = {out ^ 1, out ^ 1};
        const StepResult sr = step(m, s, STAY, a, 100);
        r.push(s, a, sr.reward, sr.next, sr.done, sr.type);
    }
    REQUIRE(r.size() >= 20);
    std::vector<int64_t> idx;
    for (int64_t i = 0; i < r.size(); i++)
        idx.push_back(i);
    for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
        Learner l(make_cfg(arm, 2, 5, 1e-3, 10.0, 100));
        UpdateDebug dbg;
        const auto st = l.update(m, r, idx, &dbg);
        CHECK(std::isfinite(st.loss));
        for (int64_t b = 0; b < r.size(); b++) {
            if (r.done(b)) continue;
            const State s2 = r.next_state(b);
            for (int j = 0; j < 2; j++)
                CHECK_EQ(dbg.next_action[b][j].item<int64_t>(),
                         static_cast<int64_t>(__builtin_ctz(ghost_legal(m, s2.ghost[j]))));
        }
    }
}

PM_TEST(rl_terminal_target_equals_reward) {
    const Maze m = load_map("loops_a");
    const int H = 20;
    for (int k : {1, 2}) {
        Replay r(2000, k);
        fill_replay(m, r, 2000, H, 1);
        int64_t caps = 0, timeouts = 0;
        for (int64_t i = 0; i < r.size(); i++) {
            if (r.capture_type(i) != CaptureType::None)
                caps++;
            else if (r.done(i))
                timeouts++;
        }
        REQUIRE(caps > 50);
        REQUIRE(timeouts > 20);
        // A batch containing every terminal entry plus some non-terminal ones.
        std::vector<int64_t> idx;
        for (int64_t i = 0; i < r.size() && idx.size() < 256; i++)
            if (r.done(i) || i % 7 == 0) idx.push_back(i);
        for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
            for (int poison = 0; poison < 3; poison++) {
                Learner l(make_cfg(arm, k, 9, 1e-3, 10.0, H));
                if (poison > 0) {
                    // Next-state values become +inf (poison 1) or NaN (poison 2); terminal
                    // targets must still be exactly r (no 0 * inf).
                    torch::NoGradGuard ng;
                    const float bad = poison == 1 ? std::numeric_limits<float>::infinity()
                                                  : std::numeric_limits<float>::quiet_NaN();
                    for (int n = 0; n < l.num_networks(); n++)
                        l.target(n)->value->bias.fill_(bad);
                }
                UpdateDebug dbg;
                const auto st = l.update(m, r, idx, &dbg);
                for (size_t b = 0; b < idx.size(); b++) {
                    const float rew = static_cast<float>(r.reward(idx[b]));
                    const int64_t bi = static_cast<int64_t>(b);
                    if (arm == Arm::VDN) {
                        const float y = dbg.target[bi].item<float>();
                        if (r.done(idx[b]))
                            CHECK_EQ(y, rew);
                        else if (poison == 0)
                            CHECK(std::isfinite(y));
                        else
                            CHECK(!std::isfinite(y));
                    } else {
                        for (int j = 0; j < k; j++) {
                            const float y = dbg.target[bi][j].item<float>();
                            if (r.done(idx[b]))
                                CHECK_EQ(y, rew);
                            else if (poison == 0)
                                CHECK(std::isfinite(y));
                            else
                                CHECK(!std::isfinite(y));
                        }
                    }
                }
                if (poison == 0) {
                    CHECK(std::isfinite(st.loss));
                    // Non-terminal: y = r + gamma * Q_target(s', argmax_online).
                    for (size_t b = 0; b < idx.size(); b++) {
                        if (r.done(idx[b])) continue;
                        const int64_t bi = static_cast<int64_t>(b);
                        if (arm == Arm::VDN) {
                            const float expect = static_cast<float>(r.reward(idx[b])) +
                                                 0.99f * dbg.next_value[bi].sum().item<float>();
                            CHECK_NEAR(dbg.target[bi].item<float>(), expect, 1e-6);
                        } else {
                            for (int j = 0; j < k; j++)
                                CHECK_NEAR(dbg.target[bi][j].item<float>(),
                                           static_cast<float>(r.reward(idx[b])) +
                                               0.99f * dbg.next_value[bi][j].item<float>(),
                                           1e-6);
                        }
                    }
                }
            }
        }
    }
}

PM_TEST(rl_loss_finite_and_stats) {
    const Maze m = load_map("loops_a");
    const int H = 20, k = 2;
    Replay r(3000, k);
    fill_replay(m, r, 3000, H, 2);
    for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
        Learner l(make_cfg(arm, k, 4, 1e-3, 10.0, H));
        for (int u = 0; u < 30; u++) {
            Stream st(stream_key("replay-sample", 4, static_cast<uint64_t>(u)));
            const auto idx = r.sample(64, st);
            UpdateDebug dbg;
            const auto s = l.update(m, r, idx, &dbg);
            CHECK(std::isfinite(s.loss));
            CHECK(s.loss >= 0.0);
            CHECK(std::isfinite(s.fitted_min) && std::isfinite(s.fitted_max) &&
                  std::isfinite(s.fitted_mean));
            CHECK(s.fitted_min <= s.fitted_mean && s.fitted_mean <= s.fitted_max);
            CHECK_EQ(s.fitted_count, arm == Arm::VDN ? 64 : 64 * k);
            CHECK(std::isfinite(s.grad_norm_max));
            // The loss matches the plan's formula computed independently.
            const auto huber = [](const torch::Tensor& d) {
                const auto ad = d.abs();
                return torch::where(ad <= 1.0, 0.5 * d * d, ad - 0.5);
            };
            double ref;
            if (arm == Arm::VDN) {
                ref = huber(dbg.q_taken.sum(1) - dbg.target).mean().item<double>();
                CHECK(torch::equal(dbg.fitted, dbg.q_taken.sum(1)));
            } else {
                ref = huber(dbg.q_taken - dbg.target).sum(1).div(k).mean().item<double>();
            }
            CHECK_NEAR(s.loss, ref, 1e-6);
        }
        CHECK_EQ(l.updates(), 30);
    }
}

namespace {

// Runs 10 updates for the three arms at k=1 and compares everything bit for bit. nstep > 1 uses
// a replay of whole episodes (n-step windows need consecutive entries).
void k1_equivalence(double clip, int nstep = 1) {
    const Maze m = load_map("loops_a");
    const int H = 20;
    Replay r(1000, 1);
    if (nstep == 1)
        fill_replay(m, r, 1000, H, 3);
    else
        fill_episodes(m, r, 1000, H, 3);
    const Arm arms[3] = {Arm::Independent, Arm::Shared, Arm::VDN};
    std::vector<std::unique_ptr<Learner>> ls;
    for (Arm arm : arms)
        ls.push_back(std::make_unique<Learner>(make_cfg(arm, 1, 7, 1e-3, clip, H, nstep)));
    // Identical initialisation.
    for (int i = 1; i < 3; i++) {
        CHECK(same_params(*ls[0]->online(0), *ls[static_cast<size_t>(i)]->online(0)));
        CHECK(same_params(*ls[0]->target(0), *ls[static_cast<size_t>(i)]->target(0)));
    }
    bool clipped = false;
    for (int u = 0; u < 10; u++) {
        Stream st(stream_key("replay-sample", 7, static_cast<uint64_t>(u)));
        const auto idx = r.sample(64, st);
        UpdateDebug d[3];
        UpdateStats s[3];
        for (int i = 0; i < 3; i++)
            s[i] = ls[static_cast<size_t>(i)]->update(m, r, idx, &d[i]);
        clipped = clipped || d[0].grad_norm[0] > clip;
        for (int i = 1; i < 3; i++) {
            CHECK(torch::equal(d[0].q_taken, d[i].q_taken));
            CHECK(torch::equal(d[0].fitted.flatten(), d[i].fitted.flatten()));
            CHECK(torch::equal(d[0].next_action, d[i].next_action));
            CHECK(torch::equal(d[0].next_value, d[i].next_value));
            CHECK(torch::equal(d[0].target.flatten(), d[i].target.flatten()));
            CHECK(torch::equal(d[0].loss, d[i].loss));
            CHECK_EQ(s[0].loss, s[i].loss);
            CHECK_EQ(d[0].grad_norm[0], d[i].grad_norm[0]);
            REQUIRE(d[0].grads[0].size() == d[i].grads[0].size());
            for (size_t p = 0; p < d[0].grads[0].size(); p++) {
                CHECK(torch::equal(d[0].grads[0][p], d[i].grads[0][p]));
                CHECK(torch::equal(d[0].clipped_grads[0][p], d[i].clipped_grads[0][p]));
            }
            CHECK(same_params(*ls[0]->online(0), *ls[static_cast<size_t>(i)]->online(0)));
            if (!same_params(*ls[0]->online(0), *ls[static_cast<size_t>(i)]->online(0))) {
                const auto pa = ls[0]->online(0)->parameters();
                const auto pb = ls[static_cast<size_t>(i)]->online(0)->parameters();
                for (size_t p = 0; p < pa.size(); p++)
                    CHECK(max_rel_diff(pa[p], pb[p]) <= 1e-6);
            }
        }
        if (u == 4)
            for (auto& l : ls)
                l->sync_target();
    }
    for (int i = 1; i < 3; i++)
        CHECK(same_params(*ls[0]->target(0), *ls[static_cast<size_t>(i)]->target(0)));
    // Parameters actually moved.
    Learner fresh(make_cfg(Arm::Shared, 1, 7, 1e-3, clip, H));
    CHECK(!same_params(*fresh.online(0), *ls[0]->online(0)));
    if (clip < 1.0) CHECK(clipped);
    // Acting is identical too.
    Stream e1(stream_key("explore", 7, 0)), e2(stream_key("explore", 7, 0)),
        e3(stream_key("explore", 7, 0));
    Stream* es[3] = {&e1, &e2, &e3};
    for (int64_t i = 0; i < 200; i++) {
        const State s = r.state(i);
        std::array<int, 4> a[3];
        for (int j = 0; j < 3; j++)
            a[j] = ls[static_cast<size_t>(j)]->act(m, s, 0.2, *es[j]);
        CHECK(a[0] == a[1]);
        CHECK(a[0] == a[2]);
    }
}

} // namespace

PM_TEST(rl_k1_equivalence_of_arms) {
    k1_equivalence(10.0);
}

PM_TEST(rl_k1_equivalence_of_arms_with_active_clipping) {
    k1_equivalence(1e-3);
}

PM_TEST(rl_k1_equivalence_of_arms_nstep3) {
    k1_equivalence(10.0, 3);
    k1_equivalence(1e-3, 3);
}

// ---------------------------------------------------------------------------------------------
// n-step returns

namespace {

// Independent n-step window of entry i (straight from the stored entries, double precision).
struct RefWindow {
    int m = 0;
    double R = 0.0, disc = 1.0;
    bool done = false;
    int64_t last = 0;
};
RefWindow ref_window(const Replay& r, int64_t i, int n, double gamma) {
    RefWindow w;
    const int64_t newest = (r.pushed() - 1) % r.capacity();
    int64_t j = i;
    while (true) {
        w.R += w.disc * r.reward(j);
        w.disc *= gamma;
        w.m++;
        w.last = j;
        w.done = r.done(j);
        if (w.done || w.m == n || j == newest) break;
        j = (j + 1) % r.capacity();
    }
    return w;
}

bool states_equal(const State& a, const State& b) {
    if (a.pac != b.pac || a.t != b.t || a.k != b.k) return false;
    for (int j = 0; j < a.k; j++)
        if (a.ghost[j] != b.ghost[j]) return false;
    return true;
}

} // namespace

PM_TEST(rl_nstep_batch_windows) {
    // Windows of n consecutive entries: reward sum, s_{t+m}, done, gamma^m; cut at CAPTURE, at
    // TIMEOUT and at the newest entry; the ring wraps (capacity 700 < 1500 pushed).
    const Maze m = load_map("loops_a");
    const int H = 20;
    const double gamma = 0.99;
    for (int k : {1, 2}) {
        Replay r(700, k);
        fill_episodes(m, r, 1500, H, 11 + static_cast<uint64_t>(k));
        REQUIRE(r.size() == 700);
        std::vector<int64_t> idx(static_cast<size_t>(r.size()));
        for (int64_t i = 0; i < r.size(); i++)
            idx[static_cast<size_t>(i)] = i;
        const JointBatch one = build_batch(m, r, idx, H);
        for (int n : {1, 2, 3, 5}) {
            const JointBatch jb = build_batch(m, r, idx, H, NStep{n, gamma});
            CHECK_EQ(jb.nstep, n);
            // obs and actions never depend on n.
            CHECK(torch::equal(jb.obs.planes, one.obs.planes));
            CHECK(torch::equal(jb.obs.ctx, one.obs.ctx));
            CHECK(torch::equal(jb.actions, one.actions));
            if (n == 1) {
                CHECK(!jb.discount.defined());
                CHECK(torch::equal(jb.reward, one.reward));
                CHECK(torch::equal(jb.done, one.done));
                CHECK(torch::equal(jb.next_obs.planes, one.next_obs.planes));
                CHECK(torch::equal(jb.next_obs.ctx, one.next_obs.ctx));
                CHECK(torch::equal(jb.next_obs.legal, one.next_obs.legal));
                continue;
            }
            REQUIRE(jb.discount.defined());
            int cut_capture = 0, cut_timeout = 0, cut_newest = 0, full = 0, reward_inside = 0;
            const int64_t newest = (r.pushed() - 1) % r.capacity();
            for (int64_t i = 0; i < r.size(); i++) {
                const RefWindow w = ref_window(r, i, n, gamma);
                CHECK_EQ(jb.steps[i].item<int64_t>(), static_cast<int64_t>(w.m));
                CHECK_EQ(jb.reward[i].item<float>(), static_cast<float>(w.R));
                CHECK_EQ(jb.discount[i].item<float>(), static_cast<float>(w.disc));
                CHECK_NEAR(jb.discount[i].item<float>(), std::pow(gamma, w.m), 1e-7);
                CHECK_EQ(jb.done[i].item<bool>(), w.done);
                // s' of the row is the s' of the window's last entry, encoded like a 1-step s'.
                CHECK(torch::equal(jb.next_obs.planes.narrow(0, i * k, k),
                                   one.next_obs.planes.narrow(0, w.last * k, k)));
                CHECK(torch::equal(jb.next_obs.ctx.narrow(0, i * k, k),
                                   one.next_obs.ctx.narrow(0, w.last * k, k)));
                CHECK(torch::equal(jb.next_obs.legal.narrow(0, i * k, k),
                                   one.next_obs.legal.narrow(0, w.last * k, k)));
                // Every step inside the window is the next step of the same episode.
                for (int64_t j = i; j != w.last; j = (j + 1) % r.capacity()) {
                    CHECK(!r.done(j));
                    CHECK(states_equal(r.next_state(j), r.state((j + 1) % r.capacity())));
                }
                if (w.done && w.m < n && r.capture_type(w.last) != CaptureType::None)
                    cut_capture++;
                else if (w.done && w.m < n)
                    cut_timeout++;
                else if (!w.done && w.m < n && w.last == newest)
                    cut_newest++;
                else
                    full++;
                if (w.m > 1 && r.reward(w.last) == 1.0) reward_inside++;
            }
            CHECK(cut_capture > 5);
            CHECK(cut_timeout > 5);
            CHECK(cut_newest >= 1 && cut_newest <= n - 1);
            CHECK_EQ(jb.steps[newest].item<int64_t>(), int64_t{1}); // no successor stored yet
            CHECK(full > 100);
            CHECK(reward_inside > 5);
        }
        // Non-consecutive entries are refused for n > 1 (but fine for n = 1).
        Replay bad(200, k);
        fill_replay(m, bad, 200, H, 4);
        std::vector<int64_t> all(200);
        for (int64_t i = 0; i < 200; i++)
            all[static_cast<size_t>(i)] = i;
        build_batch(m, bad, all, H);
        bool threw = false;
        try {
            build_batch(m, bad, all, H, NStep{3, gamma});
        } catch (const std::logic_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

PM_TEST(rl_nstep_targets_every_arm) {
    // y = R + gamma^m * where(done, 0, next) with R, gamma^m from the batch; a window ending in a
    // capture (or timeout) has y = R exactly; per-ghost for IQL, team sum for VDN.
    const Maze m = load_map("loops_a");
    const int H = 20, n = 3;
    for (int k : {1, 2}) {
        Replay r(3000, k);
        fill_episodes(m, r, 3000, H, 21 + static_cast<uint64_t>(k));
        // A batch with every entry whose 3-step window ends in a capture, plus ordinary rows.
        std::vector<int64_t> idx;
        for (int64_t i = 0; i < r.size() && idx.size() < 256; i++) {
            const RefWindow w = ref_window(r, i, n, 0.99);
            if ((w.done && w.m > 1) || i % 11 == 0) idx.push_back(i);
        }
        for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
            Learner l(make_cfg(arm, k, 9, 1e-3, 10.0, H, n));
            const JointBatch jb = build_batch(m, r, idx, H, l.nstep_options());
            UpdateDebug dbg;
            const auto st = l.update(jb, &dbg);
            CHECK(std::isfinite(st.loss));
            int terminal_multi = 0;
            for (size_t b = 0; b < idx.size(); b++) {
                const int64_t bi = static_cast<int64_t>(b);
                const RefWindow w = ref_window(r, idx[b], n, 0.99);
                const float R = static_cast<float>(w.R);
                const float g = static_cast<float>(w.disc);
                if (w.done && w.m > 1) terminal_multi++;
                if (arm == Arm::VDN) {
                    const float y = dbg.target[bi].item<float>();
                    if (w.done)
                        CHECK_EQ(y, R);
                    else
                        CHECK_NEAR(y, R + g * dbg.next_value[bi].sum().item<float>(), 1e-6);
                } else {
                    for (int j = 0; j < k; j++) {
                        const float y = dbg.target[bi][j].item<float>();
                        if (w.done)
                            CHECK_EQ(y, R);
                        else
                            CHECK_NEAR(y, R + g * dbg.next_value[bi][j].item<float>(), 1e-6);
                    }
                }
            }
            CHECK(terminal_multi > 10);
        }
    }
}

PM_TEST(rl_nstep1_bit_identical_to_one_step) {
    // n = 1 (the LearnerConfig default) keeps the one-step learner: the batch is the one-step
    // batch, the targets are r + gamma * where(done, 0, next) bit for bit, and 10 updates from
    // the same initialisation give identical parameters whether the batch comes from
    // build_batch(m, r, idx, H) or build_batch(m, r, idx, H, NStep{1, gamma}).
    const Maze m = load_map("loops_a");
    const int H = 20;
    for (int k : {1, 2}) {
        Replay r(1000, k);
        fill_episodes(m, r, 1000, H, 31);
        for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
            Learner a(make_cfg(arm, k, 3, 1e-3, 10.0, H));
            Learner b(make_cfg(arm, k, 3, 1e-3, 10.0, H, 1));
            for (int u = 0; u < 10; u++) {
                Stream st(stream_key("replay-sample", 3, static_cast<uint64_t>(u)));
                const auto idx = r.sample(64, st);
                const JointBatch j1 = build_batch(m, r, idx, H);
                const JointBatch j2 = build_batch(m, r, idx, H, NStep{1, 0.99});
                UpdateDebug da, db;
                a.update(j1, &da);
                b.update(j2, &db);
                CHECK(torch::equal(da.target, db.target));
                CHECK(torch::equal(da.loss, db.loss));
                // The one-step formula, written out.
                torch::Tensor y;
                if (arm == Arm::VDN) {
                    const auto nt = da.next_value.sum(1);
                    y = j1.reward + 0.99 * torch::where(j1.done, torch::zeros_like(nt), nt);
                } else {
                    y = j1.reward.unsqueeze(1) +
                        0.99 * torch::where(j1.done.unsqueeze(1), torch::zeros_like(da.next_value),
                                            da.next_value);
                }
                CHECK(torch::equal(da.target, y));
                if (u == 4) {
                    a.sync_target();
                    b.sync_target();
                }
            }
            for (int i = 0; i < a.num_networks(); i++)
                CHECK(same_params(*a.online(i), *b.online(i)));
        }
    }
}

PM_TEST(rl_nstep_batch_learner_mismatch_rejected) {
    const Maze m = load_map("loops_a");
    const int H = 20;
    Replay r(300, 1);
    fill_episodes(m, r, 300, H, 41);
    const std::vector<int64_t> idx = {0, 1, 2, 3};
    Learner one(make_cfg(Arm::Shared, 1, 1, 1e-3, 10.0, H, 1));
    Learner three(make_cfg(Arm::Shared, 1, 1, 1e-3, 10.0, H, 3));
    int threw = 0;
    for (auto f : std::vector<std::function<void()>>{
             [&] { one.update(build_batch(m, r, idx, H, NStep{3, 0.99})); },
             [&] { three.update(build_batch(m, r, idx, H)); },
             [&] { three.update(build_batch(m, r, idx, H, NStep{3, 0.9})); }}) {
        try {
            f();
        } catch (const std::invalid_argument&) {
            threw++;
        }
    }
    CHECK_EQ(threw, 3);
    CHECK_EQ(one.updates() + three.updates(), int64_t{0});
    // The convenience overload builds the matching batch.
    three.update(m, r, idx);
    CHECK_EQ(three.updates(), int64_t{1});
}

PM_TEST(rl_independent_nets_train_on_own_ghost_only) {
    // Changing ghost 1's actions in the batch leaves network 0's gradient unchanged and changes
    // network 1's.
    const Maze m = load_map("loops_a");
    const int H = 20, k = 2;
    Replay r(500, k);
    fill_replay(m, r, 500, H, 5);
    Stream st(stream_key("replay-sample", 1, 0));
    const auto idx = r.sample(64, st);
    JointBatch jb = build_batch(m, r, idx, H);
    JointBatch jb2 = jb;
    jb2.actions = jb.actions.clone();
    jb2.actions.select(1, 1).copy_((jb.actions.select(1, 1) + 1) % 4);
    Learner a(make_cfg(Arm::Independent, k, 2, 1e-3, 10.0, H));
    Learner b(make_cfg(Arm::Independent, k, 2, 1e-3, 10.0, H));
    CHECK(!same_params(*a.online(0), *a.online(1))); // distinct init per network
    UpdateDebug da, db;
    a.update(jb, &da);
    b.update(jb2, &db);
    bool net1_differs = false;
    for (size_t p = 0; p < da.grads[0].size(); p++) {
        CHECK(torch::equal(da.grads[0][p], db.grads[0][p]));
        if (!torch::equal(da.grads[1][p], db.grads[1][p])) net1_differs = true;
    }
    CHECK(net1_differs);
    // Network i's taken Q equals network i applied to ghost i's rows.
    torch::NoGradGuard ng;
    Learner c(make_cfg(Arm::Independent, k, 2, 1e-3, 10.0, H));
    for (int i = 0; i < k; i++) {
        const ObsBatch o = select_slot(jb.obs, k, i);
        const auto q = c.online(i)->forward(o.planes, o.ctx, o.legal);
        const auto qt = q.gather(1, jb.actions.select(1, i).unsqueeze(1)).squeeze(1);
        CHECK(torch::equal(qt, da.q_taken.select(1, i)));
    }
}

PM_TEST(rl_network_init_seeding) {
    // Same seed -> same parameters; Independent network 0 == Shared network 0; different seeds
    // and different network indices differ.
    Learner a(make_cfg(Arm::Shared, 2, 42));
    Learner b(make_cfg(Arm::Shared, 2, 42));
    Learner c(make_cfg(Arm::Shared, 2, 43));
    Learner d(make_cfg(Arm::Independent, 2, 42));
    Learner e(make_cfg(Arm::VDN, 2, 42));
    CHECK(same_params(*a.online(0), *b.online(0)));
    CHECK(!same_params(*a.online(0), *c.online(0)));
    CHECK(same_params(*a.online(0), *d.online(0)));
    CHECK(!same_params(*d.online(0), *d.online(1)));
    CHECK(same_params(*a.online(0), *e.online(0)));
    CHECK(same_params(*a.online(0), *a.target(0)));
}

PM_TEST(rl_target_sync_copies_exactly) {
    const Maze m = load_map("loops_a");
    const int H = 20, k = 2;
    Replay r(500, k);
    fill_replay(m, r, 500, H, 6);
    for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
        Learner l(make_cfg(arm, k, 8, 1e-3, 10.0, H));
        std::vector<std::vector<torch::Tensor>> before;
        for (int n = 0; n < l.num_networks(); n++) {
            std::vector<torch::Tensor> v;
            for (const auto& p : l.target(n)->parameters())
                v.push_back(p.clone());
            before.push_back(v);
        }
        for (int u = 0; u < 3; u++) {
            Stream st(stream_key("replay-sample", 8, static_cast<uint64_t>(u)));
            l.update(m, r, r.sample(32, st));
        }
        for (int n = 0; n < l.num_networks(); n++) {
            // Updates do not touch the target.
            const auto tp = l.target(n)->parameters();
            for (size_t p = 0; p < tp.size(); p++)
                CHECK(torch::equal(tp[p], before[static_cast<size_t>(n)][p]));
            CHECK(!same_params(*l.online(n), *l.target(n)));
        }
        l.sync_target();
        for (int n = 0; n < l.num_networks(); n++) {
            CHECK(same_params(*l.online(n), *l.target(n)));
            for (const auto& p : l.target(n)->parameters())
                CHECK(!p.requires_grad());
        }
        // A deep copy: further updates leave the target unchanged.
        std::vector<torch::Tensor> synced;
        for (const auto& p : l.target(0)->parameters())
            synced.push_back(p.clone());
        Stream st(stream_key("replay-sample", 8, 99));
        l.update(m, r, r.sample(32, st));
        const auto tp = l.target(0)->parameters();
        for (size_t p = 0; p < tp.size(); p++)
            CHECK(torch::equal(tp[p], synced[p]));
        CHECK(!same_params(*l.online(0), *l.target(0)));
    }
}

PM_TEST(rl_snapshot_round_trip_and_mismatch) {
    const Maze m = load_map("loops_a");
    const int H = 20;
    for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
        const int k = 2;
        Replay r(500, k);
        fill_replay(m, r, 500, H, 10);
        Learner l(make_cfg(arm, k, 12, 1e-3, 10.0, H));
        for (int u = 0; u < 3; u++) {
            Stream st(stream_key("replay-sample", 12, static_cast<uint64_t>(u)));
            l.update(m, r, r.sample(32, st));
        }
        const std::string path = tmp_path(std::string("snap_") + arm_name(arm) + ".pt");
        SnapshotMeta meta;
        meta.commit = "abc123";
        meta.joint_step = 25000;
        meta.updates = l.updates();
        meta.epsilon = 0.25;
        meta.extra = "map=loops_a\n";
        l.save_snapshot(path, meta);

        const SnapshotMeta rm = read_snapshot_meta(path);
        CHECK_EQ(rm.obs_spec, std::string(kObsSpecVersion));
        CHECK_EQ(rm.net_shape, std::string(kNetShape));
        CHECK_EQ(rm.arm, std::string(arm_name(arm)));
        CHECK_EQ(rm.k, static_cast<int64_t>(k));
        CHECK_EQ(rm.num_networks, static_cast<int64_t>(l.num_networks()));
        CHECK_EQ(rm.commit, std::string("abc123"));
        CHECK_EQ(rm.joint_step, static_cast<int64_t>(25000));
        CHECK_EQ(rm.updates, static_cast<int64_t>(3));
        CHECK_EQ(rm.epsilon, 0.25);
        CHECK_EQ(rm.extra, std::string("map=loops_a\n"));
        CHECK(!rm.torch_version.empty());

        // Round trip into a learner with a different seed: bit-exact online and target.
        Learner l2(make_cfg(arm, k, 999, 1e-3, 10.0, H));
        CHECK(!same_params(*l.online(0), *l2.online(0)));
        l2.load_snapshot(path);
        for (int n = 0; n < l.num_networks(); n++) {
            CHECK(same_params(*l.online(n), *l2.online(n)));
            CHECK(same_params(*l.online(n), *l2.target(n)));
        }
        State s = r.state(0);
        CHECK(l.q_values(m, s) == l2.q_values(m, s));

        // Mismatches are refused and leave the learner unchanged.
        auto refused = [&](Learner& target, const std::string& p) {
            std::vector<torch::Tensor> before;
            for (const auto& t : target.online(0)->parameters())
                before.push_back(t.clone());
            bool threw = false;
            try {
                target.load_snapshot(p);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            const auto after = target.online(0)->parameters();
            for (size_t i = 0; i < after.size(); i++)
                CHECK(torch::equal(after[i], before[i]));
            return threw;
        };
        const Arm other = arm == Arm::VDN ? Arm::Shared : Arm::VDN;
        Learner wrong_arm(make_cfg(other, k, 1, 1e-3, 10.0, H));
        CHECK(refused(wrong_arm, path));
        Learner wrong_k(make_cfg(arm, 3, 1, 1e-3, 10.0, H));
        CHECK(refused(wrong_k, path));

        std::vector<DuelingNet> nets;
        for (int n = 0; n < l.num_networks(); n++)
            nets.push_back(l.online(n));
        SnapshotMeta good = read_snapshot_meta(path);
        SnapshotMeta bad_obs = good;
        bad_obs.obs_spec = "obs-v0 planes=5x20x29";
        const std::string p_obs = tmp_path(std::string("bad_obs_") + arm_name(arm) + ".pt");
        write_snapshot(p_obs, bad_obs, nets);
        Learner l3(make_cfg(arm, k, 1, 1e-3, 10.0, H));
        CHECK(refused(l3, p_obs));
        SnapshotMeta bad_net = good;
        bad_net.net_shape = "cnn-v0";
        const std::string p_net = tmp_path(std::string("bad_net_") + arm_name(arm) + ".pt");
        write_snapshot(p_net, bad_net, nets);
        CHECK(refused(l3, p_net));
        // The unaltered meta written through the same low-level path loads fine.
        const std::string p_ok = tmp_path(std::string("ok_") + arm_name(arm) + ".pt");
        write_snapshot(p_ok, good, nets);
        l3.load_snapshot(p_ok);
        CHECK(same_params(*l.online(0), *l3.online(0)));
        std::filesystem::remove(path);
        std::filesystem::remove(p_obs);
        std::filesystem::remove(p_net);
        std::filesystem::remove(p_ok);
    }
}

PM_TEST(rl_parse_arm) {
    CHECK(parse_arm("independent") == Arm::Independent);
    CHECK(parse_arm("IQL") == Arm::Independent);
    CHECK(parse_arm("shared") == Arm::Shared);
    CHECK(parse_arm("VDN") == Arm::VDN);
    bool threw = false;
    try {
        parse_arm("qmix");
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}
