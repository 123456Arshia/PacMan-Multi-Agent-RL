// Oracle imitation (rl/oracle_imit.hpp): the set loss, the decentralized and joint heads, greedy
// decoding against Learner::act, snapshots in the existing evaluator, mixed-map encoding and a
// small deterministic training run.
#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "exact/oracle_data.hpp"
#include "exact/sim_table.hpp"
#include "rl/evaluate.hpp"
#include "rl/learner.hpp"
#include "rl/obs.hpp"
#include "rl/oracle_imit.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"

#include <torch/torch.h>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

// LibTorch defines a fatal CHECK macro; the harness macros must win.
#undef CHECK
#include "harness.hpp"

using namespace pm;
namespace fs = std::filesystem;

namespace {

const std::string kRoot = PM_SOURCE_DIR;

std::vector<State> random_states(const Maze& m, int count, uint64_t seed) {
    std::vector<State> out;
    Stream st(stream_key("test-oracleimit", seed, 0));
    while (static_cast<int>(out.size()) < count) {
        State s;
        s.k = 2;
        s.pac = static_cast<int>(st.uniform(static_cast<uint64_t>(m.n())));
        s.ghost[0] = static_cast<int>(st.uniform(static_cast<uint64_t>(m.n())));
        s.ghost[1] = static_cast<int>(st.uniform(static_cast<uint64_t>(m.n())));
        s.t = static_cast<int>(st.uniform(100));
        if (s.pac == s.ghost[0] || s.pac == s.ghost[1]) continue;
        out.push_back(s);
    }
    return out;
}

std::vector<ImitItem> items_of(const Maze& m, const std::vector<State>& ss) {
    std::vector<ImitItem> out;
    for (const State& s : ss)
        out.push_back(ImitItem{&m, s});
    return out;
}

ImitModelConfig model_config(ImitHead head, bool dist, bool ego, uint64_t seed = 3) {
    ImitModelConfig c;
    c.head = head;
    c.obs_dist_plane = dist;
    c.obs_egocentric = ego;
    c.seed = seed;
    c.threads = 1;
    return c;
}

bool tensors_equal(const torch::Tensor& a, const torch::Tensor& b) {
    return a.sizes() == b.sizes() && torch::equal(a, b);
}

} // namespace

PM_TEST(imit_set_loss_handles_the_joint_constraint) {
    // Marginals (0.5, 0.5, 0, 0) for both ghosts; joint index j = a0 + 4 a1.
    const float h = std::log(0.5f), z = -1e9f;
    auto lp0 = torch::tensor({h, h, z, z});
    auto lp1 = torch::tensor({h, h, z, z});
    const auto logp = (lp1.unsqueeze(1) + lp0.unsqueeze(0)).reshape({1, 16});
    auto mask = [](std::initializer_list<int> js) {
        auto t = torch::zeros({1, 16}, torch::kBool);
        for (int j : js)
            t[0][j] = true;
        return t;
    };
    // A* = {(0,0), (1,1)}: each ghost's actions are individually acceptable, but half of the
    // product mass lies on the invalid pairs (0,1) and (1,0): loss = log 2, not 0.
    CHECK_NEAR(imit_set_nll(logp, mask({0 + 4 * 0, 1 + 4 * 1})).item<double>(), std::log(2.0), 1e-6);
    // A* = the full product {0,1} x {0,1}: loss 0.
    CHECK_NEAR(imit_set_nll(logp, mask({0, 1, 4, 5})).item<double>(), 0.0, 1e-6);
    // A single optimal joint action: the usual cross-entropy.
    CHECK_NEAR(imit_set_nll(logp, mask({1})).item<double>(), std::log(4.0), 1e-6);
}

PM_TEST(imit_decentralized_logp_is_the_product_of_legal_softmaxes) {
    const Maze m = Maze::load(kRoot + "/maps/loops_a.txt");
    const std::vector<State> ss = random_states(m, 40, 1);
    const std::vector<ImitItem> items = items_of(m, ss);
    for (ImitHead head : {ImitHead::Shared, ImitHead::Independent}) {
        ImitModel model(model_config(head, false, true));
        CHECK_EQ(model.num_parameters(),
                 (head == ImitHead::Shared ? 1 : 2) * net_parameters(false));
        const ObsBatch ob = encode_items(items.data(), 40, 100, false, true);
        torch::NoGradGuard ng;
        const auto logp = model.joint_logp(ob, 40).contiguous();
        const std::vector<int> greedy = model.greedy(ob, 40);
        const float* lp = logp.data_ptr<float>();
        for (int b = 0; b < 40; b++) {
            const auto q = model.learner()->q_values(m, ss[static_cast<size_t>(b)]);
            double p[2][4];
            int best[2];
            for (int i = 0; i < 2; i++) {
                const uint8_t legal = ghost_legal(m, ss[static_cast<size_t>(b)].ghost[i]);
                double zsum = 0;
                for (int a = 0; a < 4; a++)
                    if (legal >> a & 1) zsum += std::exp(double(q[i][a]));
                for (int a = 0; a < 4; a++)
                    p[i][a] = (legal >> a & 1) ? std::exp(double(q[i][a])) / zsum : 0.0;
                best[i] = Learner::greedy(q[static_cast<size_t>(i)].data(), legal);
            }
            double total = 0;
            for (int j = 0; j < 16; j++) {
                const double pj = std::exp(double(lp[b * 16 + j]));
                CHECK_NEAR(pj, p[0][j & 3] * p[1][j >> 2], 1e-5);
                total += pj;
            }
            CHECK_NEAR(total, 1.0, 1e-5);
            // Greedy decoding = each ghost's own argmax, exactly Learner::greedy.
            CHECK_EQ(greedy[static_cast<size_t>(b)], best[0] + 4 * best[1]);
        }
    }
}

PM_TEST(imit_policy_acts_like_the_learner_in_the_evaluator) {
    const Maze m = Maze::load(kRoot + "/maps/e3/train/open_nb_s1001.txt");
    const std::vector<State> ss = random_states(m, 60, 2);
    for (ImitHead head : {ImitHead::Shared, ImitHead::Independent}) {
        for (bool dist : {false, true}) {
            auto model = std::make_unique<ImitModel>(model_config(head, dist, true));
            Learner* learner = model->learner();
            ImitEvalPolicy pol(std::move(model), "x", "y");
            for (const State& s : ss) {
                Stream a(42), b(42);
                const auto want = learner->act(m, s, 0.0, a);
                int got[4] = {-1, -1, -1, -1};
                pol.act(m, s, 0.0, b, got, nullptr);
                CHECK_EQ(got[0], want[0]);
                CHECK_EQ(got[1], want[1]);
                CHECK_EQ(a.state(), b.state()); // the same draws from the eval-ties stream
                // With eps = 1 both explore with the same draws.
                Stream c(7), d(7);
                const auto want1 = learner->act(m, s, 1.0, c);
                pol.act(m, s, 1.0, d, got, nullptr);
                CHECK_EQ(got[0], want1[0]);
                CHECK_EQ(got[1], want1[1]);
                CHECK_EQ(c.state(), d.state());
            }
        }
    }
}

PM_TEST(imit_joint_head_masks_illegal_actions_and_roundtrips) {
    const Maze m = Maze::load(kRoot + "/maps/loops_a.txt");
    const std::vector<State> ss = random_states(m, 50, 3);
    const std::vector<ImitItem> items = items_of(m, ss);
    const std::string dir = (fs::temp_directory_path() / "pm_imit_joint_test").string();
    fs::remove_all(dir);
    fs::create_directories(dir);
    for (bool dist : {false, true}) {
        ImitModel model(model_config(ImitHead::Joint, dist, true));
        CHECK_EQ(model.num_parameters(), dist ? kJointNetParametersDist : kJointNetParameters);
        const ObsBatch ob = encode_items(items.data(), 50, 100, dist, true);
        torch::NoGradGuard ng;
        const auto logp = model.joint_logp(ob, 50).contiguous();
        const std::vector<int> greedy = model.greedy(ob, 50);
        const float* lp = logp.data_ptr<float>();
        for (int b = 0; b < 50; b++) {
            const State& s = ss[static_cast<size_t>(b)];
            double total = 0;
            int best = -1;
            for (int j = 0; j < 16; j++) {
                const bool legal =
                    m.neighbor(s.ghost[0], j & 3) >= 0 && m.neighbor(s.ghost[1], j >> 2) >= 0;
                const double pj = std::exp(double(lp[b * 16 + j]));
                if (!legal) CHECK(pj < 1e-12);
                total += pj;
                if (legal && (best < 0 || lp[b * 16 + j] > lp[b * 16 + best])) best = j;
            }
            CHECK_NEAR(total, 1.0, 1e-5);
            CHECK_EQ(greedy[static_cast<size_t>(b)], best);
        }
        // Snapshot round trip: identical outputs; the format is refused by the RL loaders.
        const std::string path = dir + (dist ? "/jd.pt" : "/j.pt");
        model.save(path, "test", "note=1\n");
        auto back = ImitModel::load(path, 100, 1);
        CHECK(back->config().head == ImitHead::Joint);
        CHECK_EQ(back->config().obs_dist_plane, dist);
        CHECK(back->config().obs_egocentric);
        CHECK(tensors_equal(back->joint_logp(ob, 50), logp));
        bool threw = false;
        try {
            read_snapshot_meta(path);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        threw = false;
        try {
            make_eval_policy("snapshot:" + path, 2, 100, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        // ... and runs through the adapter in the existing evaluator's interface.
        auto pol = make_imit_eval_policy("imit:" + path, 100, 1);
        Stream st(5);
        int out[4] = {-1, -1, -1, -1};
        pol->act(m, ss[0], 0.0, st, out, nullptr);
        CHECK_EQ(out[0] + 4 * out[1], greedy[0]);
        // A horizon mismatch is refused.
        threw = false;
        try {
            ImitModel::load(path, 50, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    fs::remove_all(dir);
}

PM_TEST(imit_decentralized_snapshot_runs_in_the_existing_evaluator) {
    const Maze m = Maze::load(kRoot + "/maps/loops_a.txt");
    const std::vector<State> ss = random_states(m, 30, 4);
    const std::string dir = (fs::temp_directory_path() / "pm_imit_dec_test").string();
    fs::remove_all(dir);
    fs::create_directories(dir);
    for (ImitHead head : {ImitHead::Shared, ImitHead::Independent}) {
        ImitModel model(model_config(head, true, true, 9));
        const std::string path = dir + "/" + imit_head_name(head) + ".pt";
        model.save(path, "test", "");
        const SnapshotMeta meta = read_snapshot_meta(path);
        CHECK_EQ(meta.format, std::string("pm-snapshot-v1"));
        CHECK_EQ(meta.arm, std::string(imit_head_name(head)));
        CHECK(meta.extra.find("imitation=oracle") != std::string::npos);
        // pm_eval's loader and the imit loader choose the same actions.
        auto rl = make_eval_policy("snapshot:" + path, 2, 100, 1);
        auto im = make_imit_eval_policy("imit:" + path, 100, 1);
        for (const State& s : ss) {
            Stream a(11), b(11);
            int x[4], y[4];
            rl->act(m, s, 0.0, a, x, nullptr);
            im->act(m, s, 0.0, b, y, nullptr);
            CHECK_EQ(x[0], y[0]);
            CHECK_EQ(x[1], y[1]);
            CHECK_EQ(a.state(), b.state());
        }
    }
    fs::remove_all(dir);
}

PM_TEST(imit_encode_items_matches_encode_batch_and_mixes_maps) {
    const Maze a = Maze::load(kRoot + "/maps/loops_a.txt");
    const Maze b = Maze::load(kRoot + "/maps/e3/train/rooms_nb_s1001.txt");
    const std::vector<State> sa = random_states(a, 70, 5), sb = random_states(b, 70, 6);
    for (bool dist : {false, true})
        for (bool ego : {false, true}) {
            const std::vector<ImitItem> ia = items_of(a, sa);
            const ObsBatch one = encode_items(ia.data(), 70, 100, dist, ego, 1);
            const ObsBatch ref = encode_batch(a, sa, 100, dist, ego);
            CHECK(tensors_equal(one.planes, ref.planes));
            CHECK(tensors_equal(one.ctx, ref.ctx));
            CHECK(tensors_equal(one.legal, ref.legal));
            // Interleaved maps: every item is encoded on its own maze; threads do not matter.
            std::vector<ImitItem> mix;
            for (int i = 0; i < 70; i++) {
                mix.push_back(ImitItem{&a, sa[static_cast<size_t>(i)]});
                mix.push_back(ImitItem{&b, sb[static_cast<size_t>(i)]});
            }
            const ObsBatch m1 = encode_items(mix.data(), 140, 100, dist, ego, 1);
            const ObsBatch m4 = encode_items(mix.data(), 140, 100, dist, ego, 4);
            CHECK(tensors_equal(m1.planes, m4.planes));
            const ObsBatch rb = encode_batch(b, sb, 100, dist, ego);
            const auto even = torch::arange(0, 280, 4), odd = torch::arange(2, 280, 4);
            CHECK(tensors_equal(m1.planes.index_select(0, even), ref.planes.index_select(0, torch::arange(0, 140, 2))));
            CHECK(tensors_equal(m1.planes.index_select(0, odd), rb.planes.index_select(0, torch::arange(0, 140, 2))));
            CHECK(tensors_equal(m1.legal.index_select(0, odd + 1), rb.legal.index_select(0, torch::arange(1, 140, 2))));
        }
}

PM_TEST(imit_training_smoke_is_deterministic_and_learns) {
    const std::string dir = (fs::temp_directory_path() / "pm_imit_train_test").string();
    fs::remove_all(dir);
    fs::create_directories(dir + "/data");
    // Labelled states of two small maps: loops_a to train on, loops_b to select on.
    auto make = [&](const std::string& rel, int holdout_every) {
        const Maze m = Maze::load(kRoot + "/" + rel);
        auto w = std::make_shared<ForcedTable>(ForcedTable::build(m, 4));
        const std::vector<uint8_t> sup = p5_support_table(m, *w, 4);
        const SimTable t = SimTable::build(m, EvaderSet::P5, &sup, 4);
        const OracleContext c{m, t, w};
        OracleDataConfig dc;
        dc.traj_states = 500;
        dc.unif_states = 500;
        dc.holdout_every = holdout_every;
        generate_oracle_dataset(c, dc, {}).save(imit_dataset_path(dir + "/data", m.name(), "p5"));
    };
    make("maps/loops_a.txt", 10);
    make("maps/loops_b.txt", 1);
    {
        std::ofstream f(dir + "/train.txt");
        f << "# list\n" << kRoot << "/maps/loops_a.txt\n";
        std::ofstream g(dir + "/val.txt");
        g << kRoot << "/maps/loops_b.txt " << kRoot << "/maps/e3/starts/loops_b_test.txt P5\n";
    }
    auto run = [&](const std::string& head, const std::string& out) {
        KeyValues kv{{"head", head},          {"obs", "ego+dist"},
                     {"seed", "5"},           {"epochs", "3"},
                     {"batch", "64"},         {"threads", "1"},
                     {"train_maps", dir + "/train.txt"}, {"val_maps", dir + "/val.txt"},
                     {"data_dir", dir + "/data"},        {"out_dir", dir + "/" + out}};
        return run_imit_training(imit_train_config_from(kv), kRoot, false);
    };
    for (const std::string head : {"shared", "joint"}) {
        const ImitTrainResult r1 = run(head, head + "_a");
        const ImitTrainResult r2 = run(head, head + "_b");
        REQUIRE(r1.epochs.size() == 4);
        CHECK(r1.train_states > 800);
        CHECK(r1.heldout_states > 50);
        CHECK_EQ(r1.val_states, int64_t(1000));
        // Learns: the loss falls and the trained states' valid rate rises above the untrained one.
        CHECK(r1.epochs[3].train_loss < r1.epochs[1].train_loss);
        CHECK(r1.epochs[3].train_valid > r1.epochs[0].train_valid);
        // Deterministic given the seed.
        for (size_t e = 0; e < 4; e++) {
            CHECK_EQ(r1.epochs[e].train_loss, r2.epochs[e].train_loss);
            CHECK_EQ(r1.epochs[e].val_valid, r2.epochs[e].val_valid);
            CHECK_EQ(r1.epochs[e].heldout_valid, r2.epochs[e].heldout_valid);
        }
        CHECK_EQ(r1.best_epoch, r2.best_epoch);
        auto a = ImitModel::load(dir + "/" + head + "_a/last.pt", 100, 1);
        auto b = ImitModel::load(dir + "/" + head + "_b/last.pt", 100, 1);
        const auto pa = a->parameters(), pb = b->parameters();
        REQUIRE(pa.size() == pb.size());
        for (size_t i = 0; i < pa.size(); i++)
            CHECK(tensors_equal(pa[i], pb[i]));
        // best.pt is the selected epoch's model: its validation rate is the logged best.
        auto best = ImitModel::load(dir + "/" + head + "_a/best.pt", 100, 1);
        const auto val = load_imit_maps(dir + "/val.txt", dir + "/data", "p5", 100, kRoot);
        CHECK_NEAR(pool(eval_states(*best, val)).valid_rate(), r1.best_val_valid, 1e-12);
        double best_logged = 0;
        for (const auto& e : r1.epochs)
            best_logged = std::max(best_logged, e.val_valid);
        CHECK_EQ(r1.best_val_valid, best_logged);
    }
    // The learning-rate schedule: cosine from lr to lr_final.
    ImitTrainConfig c;
    c.epochs = 5;
    CHECK_NEAR(imit_lr(c, 1), 1e-3, 1e-15);
    CHECK_NEAR(imit_lr(c, 5), 1e-4, 1e-15);
    CHECK_NEAR(imit_lr(c, 3), 5.5e-4, 1e-12);
    // Unknown keys are refused.
    bool threw = false;
    try {
        imit_train_config_from(KeyValues{{"data_dir", "x"}, {"out_dir", "y"}, {"bogus", "1"}});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    fs::remove_all(dir);
}

namespace {

// The oracle as a ghost team for the evaluator (uniform over A*(s)).
class OracleTeam final : public EvalPolicy {
public:
    explicit OracleTeam(const OracleContext& c) : c_(c) {}
    void act(const Maze&, const State& s, double, Stream& stream, int* out,
             std::vector<float>*) override {
        const int j = oracle_act(c_, s, stream);
        out[0] = j & 3;
        out[1] = j >> 2;
    }
    std::string name() const override { return "oracle"; }
    std::string checkpoint() const override { return ""; }

private:
    const OracleContext& c_;
};

} // namespace

PM_TEST(imit_onpolicy_monitor_scores_the_policys_own_actions) {
    const Maze m = Maze::load(kRoot + "/maps/loops_a.txt");
    auto w = std::make_shared<ForcedTable>(ForcedTable::build(m, 4));
    const std::vector<uint8_t> sup = p5_support_table(m, *w, 4);
    const SimTable t = SimTable::build(m, EvaderSet::P5, &sup, 4);
    const OracleContext ctx{m, t, w};
    const StartSet starts = StartSet::load(kRoot + "/maps/e3/starts/loops_a_test.txt", m);
    auto pac = make_pacman("P5", m, w);
    // The oracle itself: every decision is in a forced state and in A*; it always captures.
    {
        OracleTeam team(ctx);
        const ImitEpisodeRow r = run_imit_episodes(m, *pac, team, starts, {}, 100, 0, 40, nullptr, &ctx);
        CHECK_EQ(r.episodes, 40);
        CHECK_EQ(r.captures, 40);
        CHECK(r.onpolicy.steps > 40);
        CHECK_EQ(r.onpolicy.forced, r.onpolicy.steps);
        CHECK_EQ(r.onpolicy.valid, r.onpolicy.steps);
        CHECK_EQ(r.onpolicy.lost, 0LL);
        CHECK_EQ(r.onpolicy.steps, static_cast<int64_t>(std::llround(r.rmst * r.episodes)));
    }
    // A scripted team: the monitor changes nothing about the episodes and counts every decision.
    {
        auto g4 = make_eval_policy("heuristic:G4", 2, 100, 1);
        std::vector<EpisodeRecord> e0, e1;
        const ImitEpisodeRow a = run_imit_episodes(m, *pac, *g4, starts, {}, 100, 0, 40, &e0);
        const ImitEpisodeRow b = run_imit_episodes(m, *pac, *g4, starts, {}, 100, 0, 40, &e1, &ctx);
        CHECK_EQ(a.captures, b.captures);
        CHECK_EQ(a.rmst, b.rmst);
        REQUIRE(e0.size() == e1.size());
        for (size_t i = 0; i < e0.size(); i++)
            CHECK_EQ(e0[i].T, e1[i].T);
        CHECK_EQ(a.onpolicy.steps, 0LL);
        CHECK_EQ(b.onpolicy.steps, static_cast<int64_t>(std::llround(b.rmst * b.episodes)));
        CHECK(b.onpolicy.forced <= b.onpolicy.steps);
        CHECK(b.onpolicy.valid <= b.onpolicy.forced);
        CHECK(b.onpolicy.valid < b.onpolicy.forced); // G4 is not optimal against P5
    }
}
