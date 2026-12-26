// RL initialisation from the imitation model (results/rlinit/PROTOCOL.md): the opt-in network
// variants and the max combine, Learner::init_from, the closed-form calibration, the Monte Carlo
// and oracle targets, the frozen behaviour policy and resumable training runs.
#include "exact/forced_table.hpp"
#include "exact/sim_table.hpp"
#include "rl/calibrate.hpp"
#include "rl/evaluate.hpp"
#include "rl/learner.hpp"
#include "rl/net.hpp"
#include "rl/oracle_imit.hpp"
#include "rl/replay.hpp"
#include "rl/trainer.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"

#include <torch/torch.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

// LibTorch defines a fatal CHECK macro; the harness macros must win.
#undef CHECK
#include "harness.hpp"

using namespace pm;
namespace fs = std::filesystem;

namespace {

const std::string kRoot = PM_SOURCE_DIR;

std::string tmp_dir(const std::string& name) {
    const fs::path d = fs::temp_directory_path() / "pm_test_rl_rlinit" / name;
    fs::remove_all(d);
    fs::create_directories(d);
    return d.string();
}

Maze loops_a() {
    return Maze::load(test::data_path("maps/loops_a.txt"));
}

std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Random valid states of a maze (any cells, Pac-Man on no ghost; t uniform in 0..H-1).
std::vector<State> random_states(const Maze& m, int count, uint64_t key, int H = 100) {
    Stream st(stream_key("test-rlinit-states", key, 0));
    std::vector<State> out;
    while (static_cast<int>(out.size()) < count) {
        State s;
        s.k = 2;
        s.pac = static_cast<int>(st.uniform(static_cast<uint64_t>(m.n())));
        s.ghost[0] = static_cast<int>(st.uniform(static_cast<uint64_t>(m.n())));
        s.ghost[1] = static_cast<int>(st.uniform(static_cast<uint64_t>(m.n())));
        s.t = static_cast<int>(st.uniform(static_cast<uint64_t>(H)));
        if (s.pac == s.ghost[0] || s.pac == s.ghost[1]) continue;
        out.push_back(s);
    }
    return out;
}

// A small imitation network of the ImitNetX kind (per-ghost head, ego + dist observation), saved
// as a pm-imit-x-v1 snapshot: a stand-in for results/imitm1/models/wd_last.pt.
constexpr int kW = 2, kFc = 32;
std::unique_ptr<ImitModel> small_imit_model(const std::string& path, uint64_t seed = 3) {
    ImitModelConfig mc;
    mc.head = ImitHead::Shared;
    mc.obs_dist_plane = true;
    mc.obs_egocentric = true;
    mc.seed = seed;
    mc.width = kW;
    mc.fc = kFc;
    auto mdl = std::make_unique<ImitModel>(mc);
    mdl->save(path, "test", "");
    return mdl;
}

LearnerConfig matching_learner_config() {
    LearnerConfig lc;
    lc.arm = Arm::VDN;
    lc.obs_dist_plane = true;
    lc.obs_egocentric = true;
    lc.net_width = kW;
    lc.net_fc = kFc;
    lc.combine_max = true;
    return lc;
}

// The imitation model's greedy joint action at s (the path pm_imit episodes uses).
int imit_greedy(ImitModel& mdl, const Maze& m, const State& s) {
    const ImitItem it{&m, s};
    const ObsBatch ob = encode_items(&it, 1, 100, true, true, 1);
    return mdl.greedy(ob, 1)[0];
}

// The trainer config of the fine-tuning arms on loops_a with the small network.
TrainConfig ft_config(const std::string& out, const std::string& init) {
    KeyValues kv = load_key_values(test::data_path("configs/smoke.cfg"));
    apply_overrides(kv, {"arm=vdn", "out_dir=" + out, "val_every=0", "exclude_starts=",
                         "obs_dist_plane=1", "obs_egocentric=1",
                         "net_width=" + std::to_string(kW), "net_fc=" + std::to_string(kFc),
                         "combine=max", "init=" + init, "warmup_eps=0.05", "eps_start=0.05",
                         "eps_end=0.05", "eps_steps=1", "lr=1e-4", "log_every=100"});
    return train_config_from(kv);
}

bool same_snapshot_parameters(const std::string& a, const std::string& b) {
    Learner la(Learner::config_from_snapshot(a, 100, 1)), lb(Learner::config_from_snapshot(b, 100, 1));
    la.load_snapshot(a);
    lb.load_snapshot(b);
    if (la.adv_scale() != lb.adv_scale()) return false;
    const auto pa = la.online(0)->parameters(), pb = lb.online(0)->parameters();
    if (pa.size() != pb.size()) return false;
    for (size_t i = 0; i < pa.size(); i++)
        if (!torch::equal(pa[i], pb[i])) return false;
    return true;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// 1. Defaults: nothing changes.

PM_TEST(rlinit_defaults_are_the_registered_network) {
    CHECK_EQ(net_shape_of(false, 1, 64, false), std::string(kNetShape));
    CHECK_EQ(net_shape_of(true, 1, 64, false), std::string(kNetShapeDist));
    DuelingNet def(6), same(6, 1, 64);
    CHECK_EQ(count_parameters(*def), kNetParameters);
    CHECK_EQ(count_parameters(*same), kNetParameters);
    DuelingNet wide(7, 4, 256);
    CHECK_EQ(count_parameters(*wide), static_cast<int64_t>(1391749)); // 1,391,492 + value head

    // A default learner's snapshot has none of the new fields and reads back as the default.
    const std::string dir = tmp_dir("defaults");
    LearnerConfig lc;
    lc.arm = Arm::VDN;
    Learner l(lc);
    l.save_snapshot(dir + "/a.pt", SnapshotMeta{});
    {
        torch::serialize::InputArchive ar;
        ar.load_from(dir + "/a.pt");
        c10::IValue v;
        CHECK(!ar.try_read("net_width", v));
        CHECK(!ar.try_read("combine", v));
        CHECK(!ar.try_read("adv_scale", v));
    }
    const SnapshotMeta meta = read_snapshot_meta(dir + "/a.pt");
    CHECK_EQ(meta.net_shape, std::string(kNetShape));
    CHECK_EQ(meta.net_width, static_cast<int64_t>(1));
    CHECK_EQ(meta.combine, std::string("mean"));
    CHECK(!Learner::config_from_snapshot(dir + "/a.pt", 100, 1).variant());

    // The canonical config text of a default config names none of the new keys, and the
    // warm-up epsilon is 1.
    const TrainConfig c;
    const std::string text = train_config_text(c);
    for (const char* key : {"net_width", "net_fc", "combine", "adv_scale", "init=", "warmup_eps",
                            "calibrate", "snap_at", "target=", "tables", "behavior", "td_log",
                            "ckpt_every"})
        CHECK(text.find(key) == std::string::npos);
    CHECK_EQ(train_epsilon(c, 0), 1.0);
    CHECK_EQ(train_epsilon(c, c.warmup - 1), 1.0);
    TrainConfig c2 = c;
    c2.warmup_eps = 0.05;
    CHECK_EQ(train_epsilon(c2, 0), 0.05);
    CHECK_EQ(train_epsilon(c2, c.warmup), c.eps_start);
    // The new keys round-trip through the config text.
    const TrainConfig ft = ft_config("x", "y.pt");
    const TrainConfig back = train_config_from(parse_key_values(train_config_text(ft)));
    CHECK_EQ(train_config_text(back), train_config_text(ft));
    CHECK_EQ(back.net_width, kW);
    CHECK_EQ(back.combine, std::string("max"));
    CHECK_EQ(parse_snap_at("5,0, 5,20"), (std::vector<int64_t>{0, 5, 20}));
}

// ---------------------------------------------------------------------------------------------
// 3. Max combine.

PM_TEST(rlinit_max_combine_values) {
    torch::manual_seed(11);
    const int64_t B = 500;
    const auto v = torch::randn({B, 1});
    const auto a = torch::randn({B, 4}) * 5.0;
    auto legal = torch::rand({B, 4}) < 0.6;
    legal.select(1, 2).fill_(true); // at least one legal action per row
    for (double beta : {1.0, 0.002}) {
        const auto q = dueling_combine_max(v, a, legal, beta);
        const float ninf = -std::numeric_limits<float>::infinity();
        const auto best = a.masked_fill(legal.logical_not(), ninf).argmax(1, true);
        // Q of the greedy action is V exactly; no legal action has a larger Q.
        CHECK(torch::equal(q.gather(1, best), v));
        CHECK((q.masked_fill(legal.logical_not(), ninf) <= v).all().item<bool>());
        // Q differences are beta times the advantage differences.
        const auto dq = q - q.gather(1, best), da = a - a.gather(1, best);
        CHECK((dq - beta * da).abs().max().item<double>() < 1e-5);
    }
}

// ---------------------------------------------------------------------------------------------
// 2 and 9. init_from keeps the imitation policy; snapshots of the variant load everywhere.

PM_TEST(rlinit_init_from_imitation_net_keeps_its_policy) {
    const Maze m = loops_a();
    const std::string dir = tmp_dir("init");
    auto mdl = small_imit_model(dir + "/imit.pt");
    const std::vector<State> states = random_states(m, 1200, 1);

    Learner learner(matching_learner_config());
    const std::string note = learner.init_from(dir + "/imit.pt");
    CHECK(note.find("pm-imit-x-v1") != std::string::npos);
    // The value head starts at zero, the target network is a copy.
    CHECK_EQ(learner.online(0)->value->weight.abs().max().item<double>(), 0.0);
    CHECK(torch::equal(learner.online(0)->advantage->weight, learner.target(0)->advantage->weight));

    Stream none(1);
    int masked_chosen = 0;
    for (double beta : {1.0, 0.002}) {
        // Any value head and any beta > 0 leave the greedy policy unchanged.
        std::vector<float> w(static_cast<size_t>(kFc));
        Stream ws(stream_key("test-rlinit-w", static_cast<uint64_t>(beta * 1000), 0));
        for (float& x : w)
            x = static_cast<float>(ws.uniform01() - 0.5);
        learner.set_value_head(w, 0.37f, beta);
        CHECK_EQ(learner.adv_scale(), beta);
        int differ = 0;
        for (const State& s : states) {
            const int j = imit_greedy(*mdl, m, s);
            std::array<std::array<float, 4>, 4> q{};
            const auto a = learner.act(m, s, 0.0, none, &q);
            differ += a[0] != (j & 3) || a[1] != (j >> 2);
            for (int i = 0; i < 2; i++) {
                const uint8_t legal = ghost_legal(m, s.ghost[i]);
                masked_chosen += !((legal >> a[static_cast<size_t>(i)]) & 1);
                // The greedy action has the largest Q among the legal ones.
                for (int d = 0; d < 4; d++)
                    if ((legal >> d) & 1)
                        CHECK(q[static_cast<size_t>(i)][static_cast<size_t>(d)] <=
                              q[static_cast<size_t>(i)][static_cast<size_t>(a[static_cast<size_t>(i)])]);
            }
        }
        CHECK_EQ(differ, 0);
    }
    CHECK_EQ(masked_chosen, 0);

    // Snapshot round trip (9): the variant is stored and every loader rebuilds it.
    SnapshotMeta meta;
    meta.extra = "H=100\n";
    learner.save_snapshot(dir + "/snap.pt", meta);
    const SnapshotMeta rd = read_snapshot_meta(dir + "/snap.pt");
    CHECK_EQ(rd.net_width, static_cast<int64_t>(kW));
    CHECK_EQ(rd.net_fc, static_cast<int64_t>(kFc));
    CHECK_EQ(rd.combine, std::string("max"));
    CHECK_EQ(rd.adv_scale, 0.002);
    auto as_imit = ImitModel::load(dir + "/snap.pt", 100, 1);
    auto as_eval = make_eval_policy("snapshot:" + dir + "/snap.pt", 2, 100, 1);
    int differ = 0;
    for (size_t i = 0; i < 300; i++) {
        const State& s = states[i];
        const int j = imit_greedy(*mdl, m, s);
        differ += imit_greedy(*as_imit, m, s) != j;
        int out[4] = {-1, -1, -1, -1};
        as_eval->act(m, s, 0.0, none, out, nullptr);
        differ += out[0] != (j & 3) || out[1] != (j >> 2);
    }
    CHECK_EQ(differ, 0);

    // Refusals: another width / fc, another observation, a default learner loading the variant.
    LearnerConfig bad = matching_learner_config();
    bad.net_fc = 64;
    Learner lbad(bad);
    bool threw = false;
    try {
        lbad.init_from(dir + "/imit.pt");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    LearnerConfig bad2 = matching_learner_config();
    bad2.obs_egocentric = false;
    Learner lbad2(bad2);
    threw = false;
    try {
        lbad2.init_from(dir + "/imit.pt");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    LearnerConfig plain;
    plain.arm = Arm::VDN;
    plain.obs_dist_plane = true;
    plain.obs_egocentric = true;
    Learner lplain(plain);
    threw = false;
    try {
        lplain.load_snapshot(dir + "/snap.pt");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

// ---------------------------------------------------------------------------------------------
// 4. Calibration.

PM_TEST(rlinit_replay_returns_of_a_hand_made_buffer) {
    const Maze m = loops_a();
    const std::vector<State> st = random_states(m, 6, 2);
    Replay rp(16, 2);
    const int a[2] = {0, 0};
    // Episode 0: capture at its third step. Episode 1: timeout after two steps. Then one step of
    // an unfinished episode.
    rp.push(st[0], a, 0.0, st[1], false, CaptureType::None);
    rp.push(st[1], a, 0.0, st[2], false, CaptureType::None);
    rp.push(st[2], a, 1.0, st[3], true, CaptureType::SameCell);
    rp.push(st[3], a, 0.0, st[4], false, CaptureType::None);
    rp.push(st[4], a, 0.0, st[5], true, CaptureType::None);
    rp.push(st[5], a, 0.0, st[0], false, CaptureType::None);
    const ReplayReturns r = replay_returns(rp, 0.9);
    CHECK_EQ(r.episodes, static_cast<int64_t>(2));
    CHECK_EQ(r.episode, (std::vector<int64_t>{0, 0, 0, 1, 1, -1}));
    CHECK_NEAR(r.G[0], 0.81, 1e-12);
    CHECK_NEAR(r.G[1], 0.9, 1e-12);
    CHECK_NEAR(r.G[2], 1.0, 1e-12);
    CHECK_EQ(r.G[3], 0.0);
    CHECK_EQ(r.G[4], 0.0);
    CHECK_EQ(r.G[5], 0.0);

    // A wrapped ring: push order starts at the write position.
    Replay small(4, 2);
    for (int i = 0; i < 6; i++)
        small.push(st[static_cast<size_t>(i)], a, i == 4 ? 1.0 : 0.0,
                   st[static_cast<size_t>((i + 1) % 6)], i == 4, CaptureType::None);
    const ReplayReturns w = replay_returns(small, 0.5);
    CHECK_EQ(w.index, (std::vector<int64_t>{2, 3, 0, 1})); // pushes 2, 3, 4, 5
    CHECK_NEAR(w.G[0], 0.25, 1e-12);
    CHECK_NEAR(w.G[2], 1.0, 1e-12);
    CHECK_EQ(w.episode[3], static_cast<int64_t>(-1));

    // cholesky_solve on a small system.
    const std::vector<double> x = cholesky_solve({4, 2, 2, 3}, {10, 8}, 2);
    CHECK_NEAR(x[0], 1.75, 1e-12);
    CHECK_NEAR(x[1], 1.5, 1e-12);
}

PM_TEST(rlinit_calibration_recovers_planted_values) {
    const Maze m = loops_a();
    const std::string dir = tmp_dir("calib");
    small_imit_model(dir + "/imit.pt");
    const std::vector<const Maze*> mazes{&m};
    const std::vector<State> states = random_states(m, 3000, 4);
    const int F = kFc;

    // Every entry is its own finished episode, so its return is its reward. The reward is planted
    // as a linear function of the network's own regressors.
    auto build = [&](Learner& learner, double beta_true, const std::vector<double>& w_true,
                     double b_true, Replay& rp) {
        Stream as(stream_key("test-rlinit-actions", 0, 0));
        torch::NoGradGuard ng;
        for (const State& s : states) {
            int a[2];
            for (int i = 0; i < 2; i++) {
                const uint8_t legal = ghost_legal(m, s.ghost[i]);
                int dirs[4], n = 0;
                for (int d = 0; d < 4; d++)
                    if ((legal >> d) & 1) dirs[n++] = d;
                a[i] = dirs[as.uniform(static_cast<uint64_t>(n))];
            }
            const ObsBatch ob = encode_batch(m, &s, 1, 100, true, true);
            const auto f = learner.online(0)->features(ob.planes, ob.ctx).to(torch::kFloat64);
            const auto adv = learner.online(0)->advantage->forward(f.to(torch::kFloat32));
            const auto top = std::get<0>(
                adv.masked_fill(ob.legal.logical_not(), -std::numeric_limits<float>::infinity())
                    .max(1));
            double g = 2.0 * b_true;
            for (int i = 0; i < 2; i++) {
                for (int c = 0; c < F; c++)
                    g += w_true[static_cast<size_t>(c)] * f[i][c].item<double>();
                g += beta_true * static_cast<double>(adv[i][a[i]].item<float>() -
                                                     top[i].item<float>());
            }
            const StepResult r = step(m, s, STAY, a, 1000);
            rp.push(s, a, g, r.next, true, CaptureType::None);
        }
    };
    std::vector<double> w_true(static_cast<size_t>(F));
    Stream ws(stream_key("test-rlinit-wtrue", 0, 0));
    for (double& x : w_true)
        x = 0.2 * (ws.uniform01() - 0.5);

    // First pass: read the median gap g (it does not depend on the rewards).
    double gap = 0.0;
    {
        Learner learner(matching_learner_config());
        learner.init_from(dir + "/imit.pt");
        Replay rp(4000, 2);
        build(learner, 0.01, w_true, 0.2, rp);
        gap = calibrate_value_head(learner, mazes, rp, 100, 0.99, 1e-9).gap_median;
        CHECK(gap > 0.0);
    }
    // Planted beta inside the clamp range: recovered, and the head reproduces the returns.
    {
        Learner learner(matching_learner_config());
        learner.init_from(dir + "/imit.pt");
        const auto before = learner.online(0)->advantage->weight.clone();
        Replay rp(4000, 2);
        const double beta_true = 0.02 / gap;
        build(learner, beta_true, w_true, 0.2, rp);
        const CalibReport rep = calibrate_value_head(learner, mazes, rp, 100, 0.99, 1e-9);
        CHECK_EQ(rep.rows, static_cast<int64_t>(3000));
        CHECK_EQ(rep.episodes, static_cast<int64_t>(3000));
        CHECK_EQ(rep.fit_rows + rep.heldout_rows, rep.rows);
        CHECK_EQ(rep.heldout_rows, static_cast<int64_t>(600));
        CHECK_NEAR(rep.beta_ls, beta_true, 0.02 * beta_true);
        CHECK(!rep.clamped_lo && !rep.clamped_hi && !rep.floor_forced);
        CHECK_EQ(rep.beta, rep.beta_ls);
        CHECK_EQ(learner.adv_scale(), rep.beta);
        CHECK(rep.r2_fit_ls > 0.9999);
        CHECK(rep.r2_heldout_used > 0.999);
        // The advantage head (the policy) is untouched; the target network got the same head.
        CHECK(torch::equal(before, learner.online(0)->advantage->weight));
        CHECK(torch::equal(learner.online(0)->value->weight, learner.target(0)->value->weight));
        // Q_tot of the taken joint action equals the stored return.
        double worst = 0.0;
        for (int64_t i = 0; i < 200; i++) {
            const State s = rp.state(i);
            const ObsBatch ob = encode_batch(m, &s, 1, 100, true, true);
            const auto q = learner.q_batch(0, ob);
            const double tot = static_cast<double>(q[0][rp.at(i).act[0]].item<float>()) +
                               static_cast<double>(q[1][rp.at(i).act[1]].item<float>());
            worst = std::max(worst, std::fabs(tot - rp.reward(i)));
        }
        CHECK(worst < 2e-3);
    }
    // A planted beta above the range is clamped to 0.05 / g; a negative one to 0.005 / g.
    {
        Learner learner(matching_learner_config());
        learner.init_from(dir + "/imit.pt");
        Replay rp(4000, 2);
        build(learner, 0.2 / gap, w_true, 0.2, rp);
        const CalibReport rep = calibrate_value_head(learner, mazes, rp, 100, 0.99, 1e-9);
        CHECK(rep.clamped_hi || rep.floor_forced);
        CHECK(rep.beta <= 0.05 / gap * (1 + 1e-12));
        Learner l2(matching_learner_config());
        l2.init_from(dir + "/imit.pt");
        Replay rp2(4000, 2);
        build(l2, -0.01, w_true, 0.2, rp2);
        const CalibReport rep2 = calibrate_value_head(l2, mazes, rp2, 100, 0.99, 1e-9);
        CHECK(rep2.clamped_lo);
        CHECK_NEAR(rep2.beta, 0.005 / gap, 1e-12);
    }
    // calib_beta=floor: beta = 0.005 / g by rule whatever the data say; w and b are fitted with
    // that beta fixed. With a planted beta equal to the floor the returns are reproduced; with
    // another planted beta, beta_ls still reports it but is not used.
    {
        Learner learner(matching_learner_config());
        learner.init_from(dir + "/imit.pt");
        Replay rp(4000, 2);
        build(learner, 0.005 / gap, w_true, 0.2, rp);
        const CalibReport rep = calibrate_value_head(learner, mazes, rp, 100, 0.99, 1e-9, true);
        CHECK(rep.beta_rule_floor);
        CHECK(!rep.clamped_lo && !rep.clamped_hi && !rep.floor_forced);
        CHECK_NEAR(rep.beta, 0.005 / rep.gap_median, 1e-15);
        CHECK_EQ(learner.adv_scale(), rep.beta);
        CHECK(rep.r2_heldout_used > 0.999);
        CHECK_NEAR(rep.bias, 0.2, 1e-3);
        Learner l2(matching_learner_config());
        l2.init_from(dir + "/imit.pt");
        Replay rp2(4000, 2);
        build(l2, 0.03 / gap, w_true, 0.2, rp2);
        const CalibReport rep2 = calibrate_value_head(l2, mazes, rp2, 100, 0.99, 1e-9, true);
        CHECK_NEAR(rep2.beta_ls, 0.03 / gap, 0.02 * 0.03 / gap);
        CHECK_NEAR(rep2.beta, 0.005 / rep2.gap_median, 1e-15);
        CHECK(rep2.text().find("beta_rule=floor") != std::string::npos);
    }
    // Refused: a mean-combine learner, too few episodes.
    {
        LearnerConfig lc = matching_learner_config();
        lc.combine_max = false;
        Learner mean(lc);
        Replay rp(4000, 2);
        bool threw = false;
        try {
            calibrate_value_head(mean, mazes, rp, 100, 0.99);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        Learner ok(matching_learner_config());
        threw = false;
        try {
            calibrate_value_head(ok, mazes, rp, 100, 0.99);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

// ---------------------------------------------------------------------------------------------
// 5. nstep = H: Monte Carlo targets.

PM_TEST(rlinit_nstep_H_rows_are_monte_carlo_returns) {
    const Maze m = loops_a();
    const int H = 30;
    const double gamma = 0.99;
    Replay rp(5000, 2);
    Stream rng(stream_key("test-rlinit-mc", 0, 0));
    int captures = 0, timeouts = 0;
    // Episodes with a random Pac-Man; the ghosts chase (shortest path) in every other episode.
    for (int e = 0; e < 60; e++) {
        State s = sample_start(m, 2, rng);
        while (true) {
            const uint8_t pl = pac_legal(m, s.pac);
            int pa;
            do {
                pa = static_cast<int>(rng.uniform(5));
            } while (!((pl >> pa) & 1));
            int ga[2];
            for (int i = 0; i < 2; i++) {
                const uint8_t legal = ghost_legal(m, s.ghost[i]);
                int best = -1;
                for (int d = 0; d < 4; d++) {
                    if (!((legal >> d) & 1)) continue;
                    if (e % 2 == 0) {
                        if (best < 0 || m.dist(m.neighbor(s.ghost[i], d), s.pac) <
                                            m.dist(m.neighbor(s.ghost[i], best), s.pac))
                            best = d;
                    } else if (best < 0 || rng.uniform(2) == 0) {
                        best = d;
                    }
                }
                ga[i] = best;
            }
            const StepResult r = step(m, s, pa, ga, H);
            rp.push(s, ga, r.reward, r.next, r.done, r.type);
            if (r.done) {
                captures += r.captured;
                timeouts += !r.captured;
                break;
            }
            s = r.next;
        }
    }
    CHECK(captures >= 5);
    CHECK(timeouts >= 5);
    const ReplayReturns ret = replay_returns(rp, gamma);
    std::vector<int64_t> idx;
    for (int64_t i = 0; i < rp.size(); i++)
        idx.push_back(i);
    const JointBatch jb = build_batch(m, rp, idx, H, NStep{H, gamma});
    const auto done = jb.done.contiguous();
    const auto rew = jb.reward.contiguous();
    int bad_done = 0;
    double worst = 0.0;
    for (int64_t i = 0; i < rp.size(); i++) {
        if (ret.episode[static_cast<size_t>(i)] < 0) continue;
        bad_done += !done.data_ptr<bool>()[i];
        worst = std::max(worst, std::fabs(static_cast<double>(rew.data_ptr<float>()[i]) -
                                          ret.G[static_cast<size_t>(i)]));
    }
    CHECK_EQ(bad_done, 0); // every row ends at its episode's end: no bootstrap
    CHECK(worst < 1e-6);
}

// ---------------------------------------------------------------------------------------------
// 6. Oracle target.

PM_TEST(rlinit_oracle_target_is_the_exact_minimax_value) {
    const Maze m = loops_a();
    const auto w = load_or_build_forced_table(m, forced_table_golden_path(kRoot + "/configs", m),
                                              false, 2);
    const std::vector<uint8_t> sup = p5_support_table(m, *w, 2);
    const SimTable t = SimTable::build(m, EvaderSet::P5, &sup, 2);
    const int H = 100;
    const double gamma = 0.99;
    int checked = 0, zero_by_horizon = 0, captures_now = 0;
    for (const State& s0 : random_states(m, 400, 5)) {
        for (int tt : {0, 60, 95, 99}) {
            State s = s0;
            s.t = tt;
            const JointEval je = sim_joint_eval(m, t, s, evader_options(m, EvaderSet::P5, w.get(), s));
            for (int j = 0; j < 16; j++) {
                if (!((je.legal >> j) & 1)) continue;
                const int worst = je.worst[static_cast<size_t>(j)];
                const double v = oracle_joint_value(m, t, w.get(), s, j, H, gamma);
                double want = 0.0;
                if (worst < kSimInf && worst + 1 <= H - tt) want = std::pow(gamma, worst);
                CHECK_EQ(v, want);
                if (worst == 0) {
                    CHECK_EQ(v, 1.0); // every branch captures in this step
                    captures_now++;
                }
                if (worst < kSimInf && worst + 1 > H - tt) zero_by_horizon++;
                checked++;
            }
        }
    }
    CHECK(checked > 5000);
    CHECK(zero_by_horizon > 0);
    (void)captures_now; // rare in random states; the rule is checked whenever it occurs

    // The trainer fills the batch target with it (target=oracle) and the learner uses it.
    const std::string dir = tmp_dir("oracle");
    small_imit_model(dir + "/imit.pt");
    fs::create_directories(dir + "/tables");
    t.save(sim_table_cache_path(dir + "/tables", m, EvaderSet::P5));
    TrainConfig cfg = ft_config(dir + "/run", dir + "/imit.pt");
    cfg.target = "oracle";
    cfg.tables = dir + "/tables";
    cfg.nstep = 1;
    cfg.warmup = 300;
    cfg.steps = 420;
    TrainHooks hooks;
    int batches = 0, bad = 0;
    hooks.on_batch = [&](const Replay& rp, const std::vector<int64_t>& idx, const JointBatch& jb,
                         const std::vector<const Maze*>& mazes) {
        batches++;
        if (!jb.override_target.defined() || jb.override_target.size(0) != jb.B) {
            bad++;
            return;
        }
        const auto y = jb.override_target.contiguous();
        for (size_t b = 0; b < idx.size(); b++) {
            const ReplayEntry& e = rp.at(idx[b]);
            const double want = oracle_joint_value(*mazes[0], t, w.get(), rp.state(idx[b]),
                                                   e.act[0] + 4 * e.act[1], cfg.H, cfg.gamma);
            bad += y.data_ptr<float>()[b] != static_cast<float>(want);
        }
    };
    const TrainResult r = train(cfg, kRoot, false, false, &hooks);
    CHECK_EQ(r.status, std::string("OK"));
    CHECK_EQ(batches, 30);
    CHECK_EQ(bad, 0);

    // Learner: with override_target the target is the given one.
    Learner learner(matching_learner_config());
    Replay rp(64, 2);
    const std::vector<State> st = random_states(m, 9, 6);
    for (int i = 0; i < 8; i++) {
        int act[2];
        for (int g = 0; g < 2; g++) {
            const uint8_t legal = ghost_legal(m, st[static_cast<size_t>(i)].ghost[g]);
            act[g] = 0;
            while (!((legal >> act[g]) & 1))
                act[g]++;
        }
        const StepResult sr = step(m, st[static_cast<size_t>(i)], STAY, act, 1000);
        rp.push(st[static_cast<size_t>(i)], act, 0.0, sr.next, true, CaptureType::None);
    }
    JointBatch jb = build_batch(m, rp, {0, 1, 2, 3, 4, 5, 6, 7}, 100, learner.nstep_options());
    jb.override_target = torch::full({8}, 0.625f);
    UpdateDebug dbg;
    const UpdateStats us = learner.update(jb, &dbg);
    CHECK(torch::equal(dbg.target, torch::full({8}, 0.625f)));
    CHECK(!dbg.next_value.defined());
    CHECK_NEAR(us.td_mean, (dbg.target - dbg.fitted).mean().item<double>(), 1e-7);
    CHECK_NEAR(us.td_abs_mean, (dbg.target - dbg.fitted).abs().mean().item<double>(), 1e-7);
}

// ---------------------------------------------------------------------------------------------
// freeze_trunk: only the value and advantage heads are trained; the Adam state survives a
// save_state / load_state round trip.

PM_TEST(rlinit_freeze_trunk_trains_only_the_heads) {
    const Maze m = loops_a();
    const std::string dir = tmp_dir("freeze");
    small_imit_model(dir + "/imit.pt");
    LearnerConfig lc = matching_learner_config();
    lc.freeze_trunk = true;
    lc.lr = 1e-3;
    lc.nstep = 1;
    auto make = [&]() {
        auto l = std::make_unique<Learner>(lc);
        l->init_from(dir + "/imit.pt");
        l->set_value_head(std::vector<float>(static_cast<size_t>(kFc), 0.01f), 0.1f, 0.01);
        return l;
    };
    auto learner = make();
    Replay rp(64, 2);
    const std::vector<State> st = random_states(m, 17, 9);
    Stream as(stream_key("test-rlinit-freeze", 0, 0));
    for (int i = 0; i < 16; i++) {
        int act[2];
        for (int g = 0; g < 2; g++) {
            const uint8_t legal = ghost_legal(m, st[static_cast<size_t>(i)].ghost[g]);
            int dirs[4], n = 0;
            for (int d = 0; d < 4; d++)
                if ((legal >> d) & 1) dirs[n++] = d;
            act[g] = dirs[as.uniform(static_cast<uint64_t>(n))];
        }
        const StepResult sr = step(m, st[static_cast<size_t>(i)], STAY, act, 1000);
        rp.push(st[static_cast<size_t>(i)], act, i % 3 == 0 ? 1.0 : 0.0, sr.next, true,
                CaptureType::None);
    }
    std::vector<int64_t> idx;
    for (int64_t i = 0; i < 16; i++)
        idx.push_back(i);
    auto& net = *learner->online(0);
    const auto c1 = net.conv1->weight.clone(), c2 = net.conv2->weight.clone();
    const auto fw = net.fc->weight.clone(), fb = net.fc->bias.clone();
    const auto vw = net.value->weight.clone(), aw = net.advantage->weight.clone();
    for (int u = 0; u < 5; u++)
        learner->update(m, rp, idx);
    CHECK(torch::equal(c1, net.conv1->weight));
    CHECK(torch::equal(c2, net.conv2->weight));
    CHECK(torch::equal(fw, net.fc->weight));
    CHECK(torch::equal(fb, net.fc->bias));
    CHECK(!torch::equal(vw, net.value->weight));
    CHECK(!torch::equal(aw, net.advantage->weight)); // random actions: some are not greedy

    // Resume: the saved state (with no Adam state for the frozen parameters) continues exactly.
    torch::serialize::OutputArchive out;
    learner->save_state(out);
    out.save_to(dir + "/state.pt");
    auto other = make();
    torch::serialize::InputArchive in;
    in.load_from(dir + "/state.pt");
    other->load_state(in);
    for (int u = 0; u < 3; u++) {
        learner->update(m, rp, idx);
        other->update(m, rp, idx);
    }
    const auto pa = learner->online(0)->parameters(), pb = other->online(0)->parameters();
    CHECK_EQ(pa.size(), pb.size());
    for (size_t i = 0; i < pa.size(); i++)
        CHECK(torch::equal(pa[i], pb[i]));
    CHECK(torch::equal(c1, other->online(0)->conv1->weight));
}

// ---------------------------------------------------------------------------------------------
// 8 and 10. Warm-up epsilon; the trainer's initialised agent is the imitation policy; a frozen
// behaviour policy.

PM_TEST(rlinit_trainer_acts_as_the_imitation_model_before_any_update) {
    const Maze m = loops_a();
    const std::string dir = tmp_dir("act");
    auto mdl = small_imit_model(dir + "/imit.pt");

    // Greedy warm-up (warmup_eps = 0) of the initialised learner: every stored action is the
    // imitation model's greedy action. (With the default warmup_eps = 1 they would be random.)
    TrainConfig cfg = ft_config(dir + "/init", dir + "/imit.pt");
    cfg.warmup_eps = 0.0;
    cfg.warmup = 2400; // at least 20 finished episodes for the calibration
    cfg.steps = 2404;  // one update, after the warm-up
    cfg.calibrate = true;
    TrainHooks hooks;
    int batches = 0, differ = 0;
    int64_t seen = 0, warm = 2400;
    hooks.on_batch = [&](const Replay& rp, const std::vector<int64_t>&, const JointBatch&,
                         const std::vector<const Maze*>&) {
        batches++;
        for (int64_t i = 0; i < warm; i++) { // the warm-up entries
            const int j = imit_greedy(*mdl, m, rp.state(i));
            differ += rp.at(i).act[0] != (j & 3) || rp.at(i).act[1] != (j >> 2);
            seen++;
        }
    };
    const TrainResult r = train(cfg, kRoot, false, false, &hooks);
    CHECK_EQ(r.status, std::string("OK"));
    CHECK_EQ(batches, 1);
    CHECK_EQ(seen, static_cast<int64_t>(2400));
    CHECK_EQ(differ, 0);
    // The calibrated start snapshot still acts as the imitation model, and has a value head.
    CHECK(fs::exists(dir + "/init/calib.txt"));
    auto snap = ImitModel::load(dir + "/init/snap_init.pt", 100, 1);
    int snap_differ = 0;
    for (const State& s : random_states(m, 500, 7))
        snap_differ += imit_greedy(*snap, m, s) != imit_greedy(*mdl, m, s);
    CHECK_EQ(snap_differ, 0);
    CHECK_EQ(read_snapshot_meta(dir + "/init/snap_init.pt").combine, std::string("max"));
    CHECK(slurp(dir + "/init/calib.txt").find("clamped_lo=1") != std::string::npos); // no ghost left the greedy action
    const std::string run = slurp(dir + "/init/run.txt");
    CHECK(run.find("calibration=beta ") != std::string::npos);
    CHECK(run.find("init=pm-imit-x-v1") != std::string::npos);

    // The same run with the default warm-up (eps = 1) stores random actions.
    TrainConfig rnd = ft_config(dir + "/rnd", dir + "/imit.pt");
    rnd.warmup_eps = 1.0;
    rnd.warmup = 400;
    rnd.steps = 404;
    differ = 0;
    seen = 0;
    warm = 400;
    train(rnd, kRoot, false, false, &hooks);
    CHECK(differ > 100);

    // behavior=: a random-init learner (no init) learns from the frozen model's actions; the
    // learner is never asked to act. Its own greedy actions differ from the stored ones.
    KeyValues kv = load_key_values(test::data_path("configs/smoke.cfg"));
    apply_overrides(kv, {"arm=vdn", "out_dir=" + dir + "/tandem", "val_every=0",
                         "exclude_starts=", "obs_dist_plane=1", "obs_egocentric=1",
                         "net_width=" + std::to_string(kW), "net_fc=" + std::to_string(kFc),
                         "behavior=" + dir + "/imit.pt", "warmup_eps=0", "eps_start=0",
                         "eps_end=0", "eps_steps=1", "warmup=400", "steps=404"});
    const TrainConfig tcfg = train_config_from(kv);
    LearnerConfig lc; // the trainer's learner at its first update: the same seed, no update yet
    lc.arm = Arm::VDN;
    lc.obs_dist_plane = true;
    lc.obs_egocentric = true;
    lc.net_width = kW;
    lc.net_fc = kFc;
    lc.seed = tcfg.seed;
    Learner fresh(lc);
    int beh_differ = 0, own_differ = 0;
    Stream none(1);
    TrainHooks th;
    th.on_batch = [&](const Replay& rp, const std::vector<int64_t>&, const JointBatch&,
                      const std::vector<const Maze*>&) {
        for (int64_t i = 0; i < rp.size(); i++) {
            const State s = rp.state(i);
            const int j = imit_greedy(*mdl, m, s);
            beh_differ += rp.at(i).act[0] != (j & 3) || rp.at(i).act[1] != (j >> 2);
            const auto own = fresh.act(m, s, 0.0, none);
            own_differ += rp.at(i).act[0] != own[0] || rp.at(i).act[1] != own[1];
        }
    };
    const TrainResult tr = train(tcfg, kRoot, false, false, &th);
    CHECK_EQ(tr.status, std::string("OK"));
    CHECK_EQ(beh_differ, 0);
    CHECK(own_differ > 100);
    CHECK(slurp(dir + "/tandem/run.txt").find("behavior=") != std::string::npos);
}

// ---------------------------------------------------------------------------------------------
// 7. Resume.

PM_TEST(rlinit_resumed_run_equals_uninterrupted) {
    const std::string dir = tmp_dir("resume");
    small_imit_model(dir + "/imit.pt");
    auto config = [&](const std::string& name) {
        TrainConfig c = ft_config(dir + "/" + name, dir + "/imit.pt");
        c.H = 20; // short episodes: enough finished ones for the calibration
        c.warmup = 600;
        c.steps = 3000;
        c.calibrate = true;
        c.td_log = true;
        c.snap_at = "0,400,1500,2400";
        c.ckpt_every = 500;
        return c;
    };
    // out_dir is part of the config text, so both runs use the same relative name from their own
    // working directory... simpler: the straight run and the interrupted run use one out_dir,
    // one after the other, and the straight run's files are copied away first.
    const TrainConfig c = config("run");
    const TrainResult straight = train(c, kRoot, false, false);
    CHECK_EQ(straight.status, std::string("OK"));
    CHECK_EQ(straight.resumes, 0);
    const std::vector<std::string> files{"train_log.csv", "td_log.csv",    "calib.txt",
                                         "snap_init.pt",  "snap_600.pt",   "snap_1000.pt",
                                         "snap_2100.pt",  "snap_3000.pt"};
    fs::create_directories(dir + "/straight");
    for (const std::string& f : files) {
        REQUIRE(fs::exists(dir + "/run/" + f));
        fs::copy_file(dir + "/run/" + f, dir + "/straight/" + f);
    }
    CHECK(fs::exists(dir + "/run/ckpt.pt"));
    CHECK(slurp(dir + "/run/run.txt").find("resumes=0") != std::string::npos);

    // Interrupted: stop after the 2nd checkpoint (during the update phase), then run on to the
    // 4th checkpoint and throw it away, as if the process had been killed just before writing
    // it: rows and snapshots written after the 3rd checkpoint are on disk.
    fs::remove_all(dir + "/run");
    TrainConfig stop = c;
    stop.stop_after_ckpt = 2;
    bool stopped = false;
    try {
        train(stop, kRoot, false, false);
    } catch (const TrainStopped&) {
        stopped = true;
    }
    REQUIRE(stopped);
    const size_t rows_at_stop = slurp(dir + "/run/train_log.csv").size();
    stopped = false;
    try {
        train(stop, kRoot, false, false); // resumes; stops after two more checkpoints
    } catch (const TrainStopped&) {
        stopped = true;
    }
    REQUIRE(stopped);
    CHECK(slurp(dir + "/run/train_log.csv").size() > rows_at_stop);
    REQUIRE(fs::exists(dir + "/run/ckpt.prev.pt"));
    fs::remove(dir + "/run/ckpt.pt");
    fs::rename(dir + "/run/ckpt.prev.pt", dir + "/run/ckpt.pt");
    {
        std::ofstream junk(dir + "/run/train_log.csv", std::ios::app);
        junk << "999999,partial row without its newline";
    }
    // Another config is refused and nothing is lost.
    TrainConfig other = c;
    other.lr = 2e-4;
    bool refused = false;
    try {
        train(other, kRoot, false, false);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused);
    const TrainResult resumed = train(c, kRoot, false, false);
    CHECK_EQ(resumed.status, std::string("OK"));
    CHECK_EQ(resumed.resumes, 2);
    CHECK_EQ(resumed.joint_steps, straight.joint_steps);
    CHECK_EQ(resumed.episodes, straight.episodes);
    CHECK_EQ(resumed.updates, straight.updates);
    CHECK_EQ(resumed.captures, straight.captures);
    for (const char* f : {"train_log.csv", "td_log.csv", "calib.txt"})
        CHECK(slurp(dir + "/run/" + f) == slurp(dir + "/straight/" + f));
    for (const std::string& f : files)
        if (f.rfind("snap_", 0) == 0) {
            CHECK(same_snapshot_parameters(dir + "/run/" + f, dir + "/straight/" + f));
            CHECK(slurp(dir + "/run/" + f) == slurp(dir + "/straight/" + f));
        }
    CHECK(slurp(dir + "/run/run.txt").find("resumes=2") != std::string::npos);
    CHECK(slurp(dir + "/run/run.txt").find("status=OK") != std::string::npos);

    // ckpt_every with validation is refused; without ckpt_every an out_dir with outputs is
    // still refused.
    bool threw = false;
    try {
        KeyValues kv = parse_key_values(train_config_text(c));
        apply_overrides(kv, {"val_every=1000"});
        train_config_from(kv);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    TrainConfig plain = c;
    plain.ckpt_every = 0;
    threw = false;
    try {
        train(plain, kRoot, false, false);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}
