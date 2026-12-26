// Diagnostics of the oracle-imitation experiment (rl/imit_diag.hpp, results/imitdiag): the
// collision counter, the cheap input keys against the real encoder on a hand map with a
// translation symmetry, the opt-in networks' snapshots, and DAgger determinism.
#include "exact/forced_table.hpp"
#include "exact/oracle_data.hpp"
#include "exact/sim_table.hpp"
#include "rl/imit_diag.hpp"
#include "rl/oracle_imit.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"
#include "sim/startset.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <fstream>
#include <map>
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

std::string grid_text(const std::vector<std::pair<int, int>>& free_cells) {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (auto [r, c] : free_cells)
        g[static_cast<size_t>(r)][static_cast<size_t>(c)] = '.';
    std::string text;
    for (const auto& row : g)
        text += row + "\n";
    return text;
}

// Row 5, all 29 columns free: a 29-cycle through the horizontal wrap edge. Every translation
// along the row maps the maze to itself.
Maze ring() {
    std::vector<std::pair<int, int>> f;
    for (int c = 0; c < Maze::kCols; c++)
        f.emplace_back(5, c);
    return Maze::from_text(grid_text(f), "ring");
}

struct Tables {
    std::shared_ptr<ForcedTable> w;
    std::unique_ptr<SimTable> t;
};
Tables tables_of(const Maze& m) {
    Tables x;
    x.w = std::make_shared<ForcedTable>(ForcedTable::build(m, 2));
    const std::vector<uint8_t> sup = p5_support_table(m, *x.w, 2);
    x.t = std::make_unique<SimTable>(SimTable::build(m, EvaderSet::P5, &sup, 2));
    return x;
}

bool tensors_equal(const torch::Tensor& a, const torch::Tensor& b) {
    return a.sizes() == b.sizes() && torch::equal(a, b);
}

} // namespace

PM_TEST(imitdiag_collision_counter_hand_cases) {
    // key 1: three items with a common action (bit 0)          -> collision, no conflict
    // key 2: sets {0}, {1}, {0}                                 -> conflict, 1 unavoidable, disjoint pair
    // key 3: sets {0,1}, {1,2}, {0,2}: pairwise overlapping, no common action
    //                                                           -> conflict, 1 unavoidable, no disjoint pair
    // key 4: one item                                           -> no collision
    std::vector<KeyedSet> items = {
        {1, 0b0011}, {2, 0b0001}, {3, 0b0011}, {1, 0b0001}, {2, 0b0010}, {3, 0b0110},
        {1, 0b0101}, {2, 0b0001}, {3, 0b0101}, {4, 0b1000},
    };
    const CollisionStats s = count_collisions(items, 4);
    CHECK_EQ(s.items, int64_t(10));
    CHECK_EQ(s.groups, int64_t(4));
    CHECK_EQ(s.collision_groups, int64_t(3));
    CHECK_EQ(s.collision_items, int64_t(9));
    CHECK_EQ(s.conflict_groups, int64_t(2));
    CHECK_EQ(s.conflict_items, int64_t(6));
    CHECK_EQ(s.disjoint_pair_groups, int64_t(1));
    CHECK_EQ(s.unavoidable, int64_t(2));
    // Joint masks use 16 bits.
    std::vector<KeyedSet> joint = {{7, 0x8000}, {7, 0x0001}, {7, 0x8000}};
    const CollisionStats j = count_collisions(joint, 16);
    CHECK_EQ(j.conflict_groups, int64_t(1));
    CHECK_EQ(j.unavoidable, int64_t(1));
    // The product / marginal counts of one state.
    LabelStructure ls;
    ls.add(static_cast<uint16_t>((1u << (0 + 4 * 1)) | (1u << (1 + 4 * 0))), 0xffff, true);
    CHECK_EQ(ls.nonproduct, int64_t(1));        // {(0,1), (1,0)} is not a product set
    CHECK_EQ(ls.marg_invalid_low, int64_t(1));  // lowest argmaxes (0, 0) are not in it
    CHECK_EQ(ls.marg_invalid_any, int64_t(1));
    CHECK_EQ(ls.same_cell_nodiag, int64_t(1));  // no (a, a)
    LabelStructure pr;
    pr.add(static_cast<uint16_t>((1u << 0) | (1u << 1) | (1u << 4) | (1u << 5)), 0xffff, false);
    CHECK_EQ(pr.nonproduct, int64_t(0));
    CHECK_EQ(pr.marg_invalid_any, int64_t(0));
    CHECK_EQ(pr.sum_optimal, int64_t(4));
}

PM_TEST(imitdiag_input_keys_match_the_encoder_on_a_symmetric_hand_map) {
    const Maze m = ring();
    REQUIRE(m.n() == 29);
    // Equal keys <=> equal exact-input hashes, over every state and both slots, per variant.
    for (const ObsVariant& v : kObsVariants) {
        const ObsKeyTable kt(m, 100, v.dist_plane, v.egocentric);
        CHECK_EQ(kt.distinct_wall_planes(), 1);
        std::map<uint64_t, uint64_t> h2k, k2h;
        int bad = 0;
        for (int p = 0; p < 29; p++)
            for (int a = 0; a < 29; a++)
                for (int b = 0; b < 29; b++) {
                    State s;
                    s.k = 2;
                    s.pac = p;
                    s.ghost[0] = a;
                    s.ghost[1] = b;
                    s.t = (p * 7 + a) % 100; // the time feature is not part of the key
                    for (int slot = 0; slot < 2; slot++) {
                        const uint64_t h =
                            obs_input_hash(m, s, slot, 100, v.dist_plane, v.egocentric);
                        const uint64_t k = kt.key(p, slot ? b : a, slot ? a : b, slot);
                        bad += h2k.emplace(h, k).first->second != k;
                        bad += k2h.emplace(k, h).first->second != h;
                    }
                }
        CHECK_EQ(bad, 0);
        // Allocentric: every (state, slot) input is distinct. Egocentric: the 29 translates of a
        // state give one input.
        const size_t inputs = 29 * 29 * 29 * 2;
        CHECK_EQ(h2k.size(), v.egocentric ? inputs / 29 : inputs);
    }
    // With the time feature the hash changes with t; without it, it does not.
    State s;
    s.k = 2;
    s.pac = 0;
    s.ghost[0] = 9;
    s.ghost[1] = 20;
    s.t = 3;
    State s2 = s;
    s2.t = 50;
    CHECK_EQ(obs_input_hash(m, s, 0, 100, true, true), obs_input_hash(m, s2, 0, 100, true, true));
    CHECK(obs_input_hash(m, s, 0, 100, true, true, true) !=
          obs_input_hash(m, s2, 0, 100, true, true, true));
    CHECK(obs_input_hash(m, s, 0, 100, true, true) != obs_input_hash(m, s, 1, 100, true, true));

    // The whole map: the egocentric inputs collide in groups of 29 translates, and because the
    // translation is a symmetry of the game the colliding states share their optimal actions.
    const Tables tb = tables_of(m);
    const OracleContext ctx{m, *tb.t, tb.w};
    const ObsDiagMap d = obs_diag_map(ctx, 100, 2, nullptr);
    int64_t states = 0;
    for (int p = 0; p < 29; p++)
        for (int a = 0; a < 29; a++)
            for (int b = 0; b < 29; b++)
                states += p != a && p != b && tb.t->at(p, a, b) != SimTable::kNotForced;
    REQUIRE(states > 0);
    CHECK_EQ(d.all.n, states);
    CHECK_EQ(d.view[0].joint.collision_groups, int64_t(0)); // plain
    CHECK_EQ(d.view[0].ghost[0].collision_groups, int64_t(0));
    for (int v = 1; v < 3; v++) {
        CHECK_EQ(d.view[v].distinct_wall_planes, 1);
        for (const CollisionStats* c :
             {&d.view[v].joint, &d.view[v].ghost[0], &d.view[v].ghost[1]}) {
            CHECK_EQ(c->items, states);
            CHECK_EQ(c->collision_items, states); // every state has its 28 translates
            CHECK_EQ(c->groups * 29, states);
            CHECK_EQ(c->conflict_groups, int64_t(0));
            CHECK_EQ(c->unavoidable, int64_t(0));
        }
    }
    // A decision maker that sees only Pac-Man's cell cannot be right everywhere: the counter
    // reports a conflict for that key.
    std::vector<KeyedSet> blind;
    for (int p = 0; p < 29; p++)
        for (int a = 0; a < 29; a++)
            for (int b = 0; b < 29; b++) {
                if (p == a || p == b || tb.t->at(p, a, b) == SimTable::kNotForced) continue;
                State st;
                st.k = 2;
                st.pac = p;
                st.ghost[0] = a;
                st.ghost[1] = b;
                blind.push_back(KeyedSet{static_cast<uint64_t>(p), ctx.eval(st).optimal});
            }
    const CollisionStats bs = count_collisions(blind, 16);
    CHECK_EQ(bs.groups, int64_t(29));
    CHECK_EQ(bs.conflict_groups, int64_t(29));
    CHECK(bs.unavoidable > 0);
}

PM_TEST(imitdiag_wide_net_snapshot_round_trip) {
    const std::string dir = (fs::temp_directory_path() / "pm_imitdiag_snap_test").string();
    fs::remove_all(dir);
    fs::create_directories(dir);
    const Maze m = Maze::load(kRoot + "/maps/e3/train/maze_b_s1002.txt");
    std::vector<ImitItem> items;
    Stream st(stream_key("test-imitdiag", 1, 0));
    while (items.size() < 40) {
        State s;
        s.k = 2;
        s.pac = static_cast<int>(st.uniform(static_cast<uint64_t>(m.n())));
        s.ghost[0] = static_cast<int>(st.uniform(static_cast<uint64_t>(m.n())));
        s.ghost[1] = static_cast<int>(st.uniform(static_cast<uint64_t>(m.n())));
        s.t = static_cast<int>(st.uniform(100));
        if (s.pac == s.ghost[0] || s.pac == s.ghost[1]) continue;
        items.push_back(ImitItem{&m, s});
    }
    struct Case {
        ImitHead head;
        const char* arch;
        int width, fc;
        bool dist;
        int64_t params;
    };
    // Parameter counts by hand: convs (in*9*out + out), fc ((flat + 6) * fc + fc), head.
    const Case cases[] = {
        // wide base, joint, 7 planes: 7*9*32+32 + 32*9*64+64 + (64*40+6)*128+128 + 256*16+16
        {ImitHead::Joint, "base", 2, 128, true, 2048 + 18496 + 328576 + 4112},
        // s1, shared, 6 planes: 6*9*16+16 + 16*9*32+32 + (32*150+6)*64+64 + 64*4+4
        {ImitHead::Shared, "s1", 1, 64, false, 880 + 4640 + 307648 + 260},
        // deep, shared, 7 planes: 1024 + 4640 + 32*9*32+32 + (32*40+6)*32+32 + 32*4+4
        {ImitHead::Shared, "deep", 1, 32, true, 1024 + 4640 + 9248 + 41184 + 132},
    };
    int idx = 0;
    for (const Case& c : cases) {
        ImitModelConfig mc;
        mc.head = c.head;
        mc.obs_dist_plane = c.dist;
        mc.obs_egocentric = true;
        mc.seed = 4;
        mc.arch = c.arch;
        mc.width = c.width;
        mc.fc = c.fc;
        REQUIRE(mc.extended());
        ImitModel a(mc);
        CHECK_EQ(a.num_parameters(), c.params);
        const ObsBatch ob = encode_items(items.data(), 40, 100, c.dist, true, 1);
        torch::Tensor la;
        std::vector<int> ga;
        {
            torch::NoGradGuard ng;
            a.evaluate(ob, 40, &la, &ga);
        }
        // Greedy actions are legal; the log-probabilities normalise.
        CHECK(torch::allclose(la.exp().sum(1), torch::ones({40}), 1e-5, 1e-5));
        const std::string path = dir + "/m" + std::to_string(idx++) + ".pt";
        a.save(path, "test", "labels=p5\n");
        auto b = ImitModel::load(path, 100, 1);
        CHECK(b->config().head == c.head);
        CHECK_EQ(b->config().arch, std::string(c.arch));
        CHECK_EQ(b->config().width, c.width);
        CHECK_EQ(b->config().fc, c.fc);
        CHECK_EQ(b->config().obs_dist_plane, c.dist);
        CHECK(b->config().obs_egocentric);
        torch::Tensor lb;
        std::vector<int> gb;
        {
            torch::NoGradGuard ng;
            b->evaluate(ob, 40, &lb, &gb);
        }
        CHECK(tensors_equal(la, lb));
        CHECK(ga == gb);
        for (size_t i = 0; i < ga.size(); i++) {
            const bool* lg = ob.legal.data_ptr<bool>();
            CHECK(lg[i * 8 + static_cast<size_t>(ga[i] & 3)]);
            CHECK(lg[i * 8 + 4 + static_cast<size_t>(ga[i] >> 2)]);
        }
        // Same seed, same initialisation.
        ImitModel a2(mc);
        const auto pa = a.parameters(), pb = a2.parameters();
        REQUIRE(pa.size() == pb.size());
        for (size_t i = 0; i < pa.size(); i++)
            CHECK(tensors_equal(pa[i], pb[i]));
        // A wrong horizon is refused, like the other snapshot kinds.
        bool threw = false;
        try {
            ImitModel::load(path, 50, 1);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
    // The default configuration still builds the registered networks.
    ImitModelConfig def;
    def.head = ImitHead::Joint;
    CHECK(!def.extended());
    CHECK_EQ(ImitModel(def).num_parameters(), kJointNetParameters);
    def.head = ImitHead::Shared;
    CHECK(ImitModel(def).learner() != nullptr);
    // The opt-in keys are not in a default config text and are refused when malformed.
    const ImitTrainConfig tc =
        imit_train_config_from(KeyValues{{"data_dir", "x"}, {"out_dir", "y"}});
    CHECK(imit_train_config_text(tc).find("arch") == std::string::npos);
    CHECK(imit_train_config_text(tc).find("eval_every") == std::string::npos);
    const ImitTrainConfig tw = imit_train_config_from(
        KeyValues{{"data_dir", "x"}, {"out_dir", "y"}, {"width", "2"}, {"eval_every", "5"}});
    CHECK(imit_train_config_text(tw).find("width=2") != std::string::npos);
    bool threw = false;
    try {
        imit_train_config_from(KeyValues{{"data_dir", "x"}, {"out_dir", "y"}, {"arch", "big"}});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    fs::remove_all(dir);
}

PM_TEST(imitdiag_dagger_aggregation_is_deterministic) {
    const std::string dir = (fs::temp_directory_path() / "pm_imitdiag_dagger_test").string();
    fs::remove_all(dir);
    fs::create_directories(dir + "/data");
    fs::create_directories(dir + "/golden");
    fs::create_directories(dir + "/tables");
    // A 6 x 10 open block written as a map file, its golden P5 file, a labelled state set and a
    // small benchmark start file.
    std::vector<std::pair<int, int>> f;
    for (int r = 1; r <= 6; r++)
        for (int c = 1; c <= 10; c++)
            f.emplace_back(r, c);
    const std::string map_path = dir + "/blockmap.txt";
    {
        std::ofstream o(map_path);
        o << grid_text(f);
    }
    const Maze m = Maze::load(map_path);
    const Tables tb = tables_of(m);
    {
        std::ofstream o(forced_table_golden_path(dir + "/golden", m));
        o << forced_table_golden_text(m, *tb.w);
    }
    const OracleContext ctx{m, *tb.t, tb.w};
    OracleDataConfig dc;
    dc.traj_states = 300;
    dc.unif_states = 300;
    dc.holdout_every = 10;
    generate_oracle_dataset(ctx, dc, {}).save(imit_dataset_path(dir + "/data", m.name(), "p5"));
    StartSet ss;
    ss.map_name = m.name();
    ss.map_sha256 = m.file_sha256();
    ss.k = 2;
    ss.purpose = "test";
    Stream st(stream_key("test-imitdiag-starts", 0, 0));
    for (int i = 0; i < 6; i++) {
        ss.ids.push_back(i);
        ss.starts.push_back(sample_start(m, 2, st));
    }
    ss.save(dir + "/starts.txt", m);
    {
        std::ofstream o(dir + "/set.txt");
        o << map_path << " " << dir << "/starts.txt P5\n";
    }
    auto run = [&](const std::string& head, const std::string& out, const std::string& init) {
        KeyValues kv{{"head", head},           {"obs", "ego+dist"},      {"seed", "2"},
                     {"rounds", "2"},          {"epochs0", "2"},         {"round_epochs", "1"},
                     {"batch", "64"},          {"starts_per_round", "4"}, {"eval_limit", "0"},
                     {"train_set", dir + "/set.txt"}, {"data_dir", dir + "/data"},
                     {"tables", dir + "/tables"},     {"out_dir", dir + "/" + out},
                     {"golden_dir", dir + "/golden"}};
        if (!init.empty()) kv["init"] = init;
        if (head == "joint") {
            kv["arch"] = "s1";
            kv["fc"] = "32";
        }
        return run_dagger(dagger_config_from(kv), kRoot, false);
    };
    for (const std::string head : {"shared", "joint"}) {
        const DaggerResult a = run(head, head + "_a", ""), b = run(head, head + "_b", "");
        REQUIRE(a.rounds.size() == 3);
        REQUIRE(b.rounds.size() == 3);
        CHECK_EQ(a.rounds[0].agg_states, int64_t(0));
        CHECK_EQ(a.rounds[0].epochs, 2);
        for (int r = 1; r <= 2; r++) {
            const DaggerRoundRow& x = a.rounds[static_cast<size_t>(r)];
            CHECK(x.new_states >= 4); // at least one pre-step state per episode
            CHECK(x.new_states <= 4 * 100);
            CHECK_EQ(x.collect_episodes, 4);
            CHECK_EQ(x.agg_states, a.rounds[static_cast<size_t>(r) - 1].agg_states + x.new_states);
            CHECK_EQ(x.bench_episodes, 6);
            CHECK(x.bench_forced > 0);
        }
        for (size_t r = 0; r < 3; r++) {
            CHECK_EQ(a.rounds[r].new_states, b.rounds[r].new_states);
            CHECK_EQ(a.rounds[r].train_loss, b.rounds[r].train_loss);
            CHECK_EQ(a.rounds[r].trained_valid, b.rounds[r].trained_valid);
            CHECK_EQ(a.rounds[r].dagger_valid, b.rounds[r].dagger_valid);
            CHECK_EQ(a.rounds[r].collect_valid_rate, b.rounds[r].collect_valid_rate);
            CHECK_EQ(a.rounds[r].bench_capture_rate, b.rounds[r].bench_capture_rate);
            CHECK_EQ(a.rounds[r].bench_valid_rate, b.rounds[r].bench_valid_rate);
        }
        auto ma = ImitModel::load(dir + "/" + head + "_a/last.pt", 100, 1);
        auto mb = ImitModel::load(dir + "/" + head + "_b/last.pt", 100, 1);
        const auto pa = ma->parameters(), pb = mb->parameters();
        REQUIRE(pa.size() == pb.size());
        for (size_t i = 0; i < pa.size(); i++)
            CHECK(tensors_equal(pa[i], pb[i]));
        // init=: round 0 is the given model, untrained further; the first collection therefore
        // repeats the first collection of the run that produced it.
        const DaggerResult c = run(head, head + "_c", dir + "/" + head + "_a/round_0.pt");
        CHECK_EQ(c.rounds[0].epochs, 0);
        CHECK_EQ(c.rounds[0].trained_valid, a.rounds[0].trained_valid);
        CHECK_EQ(c.rounds[0].bench_capture_rate, a.rounds[0].bench_capture_rate);
        CHECK_EQ(c.rounds[1].new_states, a.rounds[1].new_states);
        CHECK_EQ(c.rounds[1].collect_valid_rate, a.rounds[1].collect_valid_rate);
    }
    // Unknown keys are refused.
    bool threw = false;
    try {
        dagger_config_from(KeyValues{{"train_set", "a"}, {"data_dir", "b"}, {"tables", "c"},
                                     {"out_dir", "d"}, {"bogus", "1"}});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    fs::remove_all(dir);
}
