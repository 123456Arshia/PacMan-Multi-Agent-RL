// Resumable imitation runs (results/imitm1/PROTOCOL.md): an interrupted and resumed `pm_imit
// train` / `pm_imit dagger` run must give the files of an uninterrupted one; the held-out
// exclusion of the DAgger collection; the control run without DAgger states.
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

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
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

// A 6 x 10 open block as a map file with its golden P5 file, a labelled state set (every 5th
// start held out), a benchmark start file and a set file. Built once per test.
struct Fixture {
    std::string dir;
    std::unique_ptr<Maze> m;
    OracleDataset data;
    StartSet bench;

    explicit Fixture(const std::string& name) {
        dir = (fs::temp_directory_path() / name).string();
        fs::remove_all(dir);
        fs::create_directories(dir + "/data");
        fs::create_directories(dir + "/golden");
        fs::create_directories(dir + "/tables");
        std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
        for (int r = 1; r <= 6; r++)
            for (int c = 1; c <= 10; c++)
                g[static_cast<size_t>(r)][static_cast<size_t>(c)] = '.';
        const std::string map_path = dir + "/blockmap.txt";
        {
            std::ofstream o(map_path);
            for (const auto& row : g)
                o << row << "\n";
        }
        m = std::make_unique<Maze>(Maze::load(map_path));
        auto w = std::make_shared<ForcedTable>(ForcedTable::build(*m, 2));
        const std::vector<uint8_t> sup = p5_support_table(*m, *w, 2);
        const SimTable t = SimTable::build(*m, EvaderSet::P5, &sup, 2);
        {
            std::ofstream o(forced_table_golden_path(dir + "/golden", *m));
            o << forced_table_golden_text(*m, *w);
        }
        const OracleContext ctx{*m, t, w};
        OracleDataConfig dc;
        dc.traj_states = 300;
        dc.unif_states = 300;
        dc.holdout_every = 5;
        data = generate_oracle_dataset(ctx, dc, {});
        data.save(imit_dataset_path(dir + "/data", m->name(), "p5"));
        bench.map_name = m->name();
        bench.map_sha256 = m->file_sha256();
        bench.k = 2;
        bench.purpose = "test";
        Stream st(stream_key("test-imitm1-starts", 0, 0));
        for (int i = 0; i < 6; i++) {
            bench.ids.push_back(i);
            bench.starts.push_back(sample_start(*m, 2, st));
        }
        bench.save(dir + "/starts.txt", *m);
        std::ofstream o(dir + "/set.txt");
        o << map_path << " " << dir << "/starts.txt P5\n";
    }
    ~Fixture() { fs::remove_all(dir); }
};

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// The CSV without the column `drop` (0-based), i.e. without the wall-clock seconds.
std::string csv_without(const std::string& path, size_t drop) {
    std::ifstream f(path);
    std::string line, out;
    while (std::getline(f, line)) {
        std::istringstream ls(line);
        std::string cell;
        for (size_t i = 0; std::getline(ls, cell, ','); i++)
            if (i != drop) out += cell + ",";
        out += "\n";
    }
    return out;
}

bool same_parameters(const std::string& a, const std::string& b) {
    auto ma = ImitModel::load(a, 100, 1), mb = ImitModel::load(b, 100, 1);
    const auto pa = ma->parameters(), pb = mb->parameters();
    if (pa.size() != pb.size()) return false;
    for (size_t i = 0; i < pa.size(); i++)
        if (pa[i].sizes() != pb[i].sizes() || !torch::equal(pa[i], pb[i])) return false;
    return true;
}

std::string line_of(const std::string& path, const std::string& key) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line))
        if (line.rfind(key + "=", 0) == 0) return line.substr(key.size() + 1);
    return "";
}

std::array<int, 3> pkey(int p, int a, int b) {
    if (a > b) std::swap(a, b);
    return {p, a, b};
}

} // namespace

PM_TEST(imitm1_training_resumed_equals_uninterrupted) {
    Fixture fx("pm_imitm1_train_test");
    auto config = [&](const std::string& out, bool wide, bool resume, int stop_after) {
        KeyValues kv{{"head", "shared"},  {"obs", "ego+dist"}, {"seed", "3"},
                     {"epochs", "4"},     {"batch", "64"},     {"threads", "1"},
                     {"eval_every", "2"}, {"train_maps", fx.dir + "/set.txt"},
                     {"val_maps", fx.dir + "/set.txt"},        {"data_dir", fx.dir + "/data"},
                     {"out_dir", fx.dir + "/" + out}};
        if (wide) {
            kv["width"] = "2";
            kv["fc"] = "32";
        }
        if (resume) kv["resume"] = "1";
        if (stop_after) kv["stop_after"] = std::to_string(stop_after);
        return imit_train_config_from(kv);
    };
    for (const bool wide : {false, true}) {
        const std::string tag = wide ? "w" : "b";
        // a: as before the key existed. b: resume on, never interrupted. c: killed at every
        // second stop point (a kill between a log row and its checkpoint repeats the epoch, so
        // "every stop point" would never end). d: killed once, between the log row of epoch 2
        // and its checkpoint. The out_dir is part of the config, so the runs
        // that are compared with a resumed run use their own directory and the same keys.
        run_imit_training(config(tag + "_a", wide, false, 0), kRoot, false);
        run_imit_training(config(tag + "_b", wide, true, 0), kRoot, false);
        int stops = 0;
        while (true) {
            try {
                run_imit_training(config(tag + "_c", wide, true, 2), kRoot, false);
                break;
            } catch (const ImitStopped&) {
                REQUIRE(++stops < 50);
            }
        }
        CHECK(stops >= 4); // at least one per epoch
        bool stopped = false;
        try {
            run_imit_training(config(tag + "_d", wide, true, 5), kRoot, false);
        } catch (const ImitStopped&) {
            stopped = true;
        }
        CHECK(stopped);
        CHECK(!fs::exists(fx.dir + "/" + tag + "_d/train.txt"));
        run_imit_training(config(tag + "_d", wide, true, 0), kRoot, false);
        const std::string ref = csv_without(fx.dir + "/" + tag + "_a/train_log.csv", 7);
        CHECK_EQ(std::count(ref.begin(), ref.end(), '\n'), 6); // header, epochs 0..4
        for (const std::string other : {"_b", "_c", "_d"}) {
            const std::string d = fx.dir + "/" + tag + other;
            CHECK_EQ(csv_without(d + "/train_log.csv", 7), ref);
            CHECK(same_parameters(d + "/last.pt", fx.dir + "/" + tag + "_a/last.pt"));
            CHECK(same_parameters(d + "/best.pt", fx.dir + "/" + tag + "_a/best.pt"));
            CHECK_EQ(line_of(d + "/train.txt", "best_epoch"),
                     line_of(fx.dir + "/" + tag + "_a/train.txt", "best_epoch"));
        }
        CHECK_EQ(line_of(fx.dir + "/" + tag + "_a/train.txt", "resumes"), std::string(""));
        CHECK_EQ(line_of(fx.dir + "/" + tag + "_b/train.txt", "resumes"), std::string("0"));
        CHECK_EQ(line_of(fx.dir + "/" + tag + "_c/train.txt", "resumes"), std::to_string(stops));
        CHECK_EQ(line_of(fx.dir + "/" + tag + "_d/train.txt", "resumes"), std::string("1"));
        CHECK_EQ(line_of(fx.dir + "/" + tag + "_d/train.txt", "checkpoint_fallbacks"),
                 std::string(""));
        // f: killed after the checkpoint of epoch 1; two starts that are killed before they
        // write a checkpoint (each is counted as a resume); then the checkpoint is damaged, as
        // after a machine restart that lost unsynced data, and the next start falls back to the
        // checkpoint before it (epoch 0).
        const std::string f = fx.dir + "/" + tag + "_f";
        int f_stops = 0;
        for (const int at : {4, 1, 1}) {
            try {
                run_imit_training(config(tag + "_f", wide, true, at), kRoot, false);
            } catch (const ImitStopped&) {
                f_stops++;
            }
        }
        CHECK_EQ(f_stops, 3);
        REQUIRE(fs::exists(f + "/ckpt.prev.pt"));
        { std::ofstream cut(f + "/ckpt.pt", std::ios::trunc); }
        run_imit_training(config(tag + "_f", wide, true, 0), kRoot, false);
        CHECK_EQ(csv_without(f + "/train_log.csv", 7), ref);
        CHECK(same_parameters(f + "/last.pt", fx.dir + "/" + tag + "_a/last.pt"));
        CHECK_EQ(line_of(f + "/train.txt", "resumes"), std::string("3"));
        CHECK_EQ(line_of(f + "/train.txt", "checkpoint_fallbacks"), std::string("1"));
    }
    // A checkpoint of another config is refused.
    bool threw = false;
    try {
        ImitTrainConfig c = config("b_b", false, true, 0);
        c.lr = 5e-4;
        run_imit_training(c, kRoot, false);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

namespace {

DaggerConfig dagger_config(const Fixture& fx, const std::string& out, KeyValues more) {
    KeyValues kv{{"head", "shared"},      {"obs", "ego+dist"},       {"seed", "2"},
                 {"rounds", "2"},         {"epochs0", "2"},          {"round_epochs", "2"},
                 {"batch", "64"},         {"starts_per_round", "6"}, {"eval_limit", "0"},
                 {"width", "2"},          {"fc", "32"},
                 {"train_set", fx.dir + "/set.txt"}, {"data_dir", fx.dir + "/data"},
                 {"tables", fx.dir + "/tables"},     {"out_dir", fx.dir + "/" + out},
                 {"golden_dir", fx.dir + "/golden"}};
    for (const auto& [k, v] : more)
        kv[k] = v;
    return dagger_config_from(kv);
}

// Runs until finished, killed at every second stop point (a kill between the log row of a round
// and its checkpoint repeats the evaluation, so "every stop point" would never end). Returns the
// number of kills.
int run_killed_often(const Fixture& fx, const std::string& out, KeyValues more) {
    more["stop_after"] = "2";
    int stops = 0;
    while (true) {
        try {
            run_dagger(dagger_config(fx, out, more), kRoot, false);
            return stops;
        } catch (const ImitStopped&) {
            if (++stops > 200) throw std::runtime_error("never finishes");
        }
    }
}

void check_same_dagger_run(const std::string& a, const std::string& b, int rounds) {
    CHECK_EQ(csv_without(a + "/dagger_log.csv", 15), csv_without(b + "/dagger_log.csv", 15));
    CHECK_EQ(slurp(a + "/dagger_bench.csv"), slurp(b + "/dagger_bench.csv"));
    CHECK(same_parameters(a + "/last.pt", b + "/last.pt"));
    for (int r = 0; r <= rounds; r++)
        CHECK(same_parameters(a + "/round_" + std::to_string(r) + ".pt",
                              b + "/round_" + std::to_string(r) + ".pt"));
}

} // namespace

PM_TEST(imitm1_dagger_resumed_equals_uninterrupted) {
    Fixture fx("pm_imitm1_dagger_test");
    const KeyValues on{{"resume", "1"}, {"exclude_heldout", "1"}};
    // The per-ghost wide network and the existing network (a Learner inside the model).
    for (const bool base : {false, true}) {
        KeyValues keys = on;
        if (base) {
            keys["width"] = "1";
            keys["fc"] = "64";
        }
        const std::string tag = base ? "b" : "w";
        const DaggerResult a = run_dagger(dagger_config(fx, tag + "_a", keys), kRoot, false);
        REQUIRE(a.rounds.size() == 3);
        CHECK(a.rounds[1].new_states > 0);
        CHECK(a.rounds[2].steps > 0);
        const int stops = run_killed_often(fx, tag + "_c", keys);
        CHECK(stops >= 6);
        check_same_dagger_run(fx.dir + "/" + tag + "_a", fx.dir + "/" + tag + "_c", 2);
        CHECK_EQ(slurp(fx.dir + "/" + tag + "_a/dagger_states.txt"),
                 slurp(fx.dir + "/" + tag + "_c/dagger_states.txt"));
        CHECK_EQ(line_of(fx.dir + "/" + tag + "_a/dagger.txt", "resumes"), std::string("0"));
        CHECK_EQ(line_of(fx.dir + "/" + tag + "_c/dagger.txt", "resumes"), std::to_string(stops));
        // The result of a resumed run holds every round (earlier ones read from the log).
        const DaggerResult again = run_dagger(dagger_config(fx, tag + "_c", keys), kRoot, false);
        REQUIRE(again.rounds.size() == 3);
        CHECK_NEAR(again.rounds[2].bench_capture_rate, a.rounds[2].bench_capture_rate, 1e-6);
        CHECK_EQ(again.rounds[2].steps, a.rounds[2].steps);
    }
    // One kill at each of the 14 stop points in turn (2 + 2 + 2 epoch checkpoints, 2 collections,
    // 3 log rows, 3 round checkpoints), then one resume.
    for (int k = 1; k <= 15; k++) {
        const std::string out = "w_k" + std::to_string(k);
        KeyValues keys = on;
        keys["stop_after"] = std::to_string(k);
        bool stopped = false;
        try {
            run_dagger(dagger_config(fx, out, keys), kRoot, false);
        } catch (const ImitStopped&) {
            stopped = true;
        }
        CHECK_EQ(stopped, k <= 14);
        if (!stopped) continue;
        CHECK(!fs::exists(fx.dir + "/" + out + "/dagger.txt"));
        run_dagger(dagger_config(fx, out, on), kRoot, false);
        check_same_dagger_run(fx.dir + "/w_a", fx.dir + "/" + out, 2);
        CHECK_EQ(slurp(fx.dir + "/w_a/dagger_states.txt"),
                 slurp(fx.dir + "/" + out + "/dagger_states.txt"));
        CHECK_EQ(line_of(fx.dir + "/" + out + "/dagger.txt", "resumes"), std::string("1"));
    }
    // A finished run continued with more rounds equals a run with that many rounds.
    {
        KeyValues one = on;
        one["rounds"] = "1";
        run_dagger(dagger_config(fx, "w_e", one), kRoot, false);
        const DaggerResult e = run_dagger(dagger_config(fx, "w_e", on), kRoot, false);
        REQUIRE(e.rounds.size() == 3);
        check_same_dagger_run(fx.dir + "/w_a", fx.dir + "/w_e", 2);
    }
    // The resume key alone does not change a run: with and without it, same rows (the opt-in
    // columns come with either key).
    {
        const KeyValues excl{{"exclude_heldout", "1"}};
        run_dagger(dagger_config(fx, "w_n", excl), kRoot, false);
        check_same_dagger_run(fx.dir + "/w_a", fx.dir + "/w_n", 2);
        CHECK(!fs::exists(fx.dir + "/w_n/ckpt.pt"));
    }
    // A run cannot be cut back: fewer rounds than the checkpoint already holds are refused,
    // and the files of the finished run stay as they are.
    {
        KeyValues one = on;
        one["rounds"] = "1";
        const std::string before = slurp(fx.dir + "/w_a/dagger.txt");
        bool refused = false;
        try {
            run_dagger(dagger_config(fx, "w_a", one), kRoot, false);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        CHECK(refused);
        CHECK_EQ(slurp(fx.dir + "/w_a/dagger.txt"), before);
        // Also in the middle of the round after the last one asked for (round 1, after 1 of
        // its 2 epochs: stop point 6), where rounds=0 would save a half-trained model.
        KeyValues mid = on;
        mid["stop_after"] = "6";
        bool stopped = false;
        try {
            run_dagger(dagger_config(fx, "w_m", mid), kRoot, false);
        } catch (const ImitStopped&) {
            stopped = true;
        }
        CHECK(stopped);
        refused = false;
        KeyValues zero = on;
        zero["rounds"] = "0";
        try {
            run_dagger(dagger_config(fx, "w_m", zero), kRoot, false);
        } catch (const ImitStopped&) {
        } catch (const std::runtime_error&) {
            refused = true;
        }
        CHECK(refused);
        CHECK(!fs::exists(fx.dir + "/w_m/dagger.txt"));
        // A damaged checkpoint: the run falls back to the one before it and gives the same run.
        REQUIRE(fs::exists(fx.dir + "/w_m/ckpt.prev.pt"));
        { std::ofstream cut(fx.dir + "/w_m/ckpt.pt", std::ios::trunc); }
        run_dagger(dagger_config(fx, "w_m", on), kRoot, false);
        check_same_dagger_run(fx.dir + "/w_a", fx.dir + "/w_m", 2);
        CHECK_EQ(line_of(fx.dir + "/w_m/dagger.txt", "resumes"), std::string("1"));
        CHECK_EQ(line_of(fx.dir + "/w_m/dagger.txt", "checkpoint_fallbacks"), std::string("1"));
    }
    // Another config is refused.
    bool threw = false;
    try {
        KeyValues other = on;
        other["round_epochs"] = "3";
        run_dagger(dagger_config(fx, "w_a", other), kRoot, false);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

PM_TEST(imitm1_dagger_never_collects_heldout_states_or_benchmark_starts) {
    Fixture fx("pm_imitm1_exclude_test");
    std::set<std::array<int, 3>> heldout, bench;
    for (const OracleSample& o : fx.data.samples)
        if (o.heldout == kHeldout) heldout.insert(pkey(o.p, o.g0, o.g1));
    for (const State& s : fx.bench.starts)
        bench.insert(pkey(s.pac, s.ghost[0], s.ghost[1]));
    REQUIRE(heldout.size() > 20);
    const KeyValues more{{"starts_per_round", "40"}};
    KeyValues excl = more;
    excl["resume"] = "1"; // writes dagger_states.txt
    excl["exclude_heldout"] = "1";
    KeyValues plain = more;
    plain["resume"] = "1";
    const DaggerResult x = run_dagger(dagger_config(fx, "x", excl), kRoot, false);
    const DaggerResult p = run_dagger(dagger_config(fx, "p", plain), kRoot, false);
    // Reads "<map> <p> <g0> <g1> <t>" lines of a states file.
    auto count_in = [&](const std::string& path, const std::set<std::array<int, 3>>& set,
                        int64_t* total) {
        std::ifstream f(path);
        std::string line;
        int64_t n = 0;
        *total = 0;
        while (std::getline(f, line)) {
            std::istringstream ls(line);
            int map, pc, g0, g1, t;
            if (!(ls >> map >> pc >> g0 >> g1 >> t)) continue;
            (*total)++;
            n += set.count(pkey(pc, g0, g1));
        }
        return n;
    };
    int64_t total_x = 0, total_p = 0;
    CHECK_EQ(count_in(fx.dir + "/x/dagger_states.txt", heldout, &total_x), int64_t(0));
    CHECK_EQ(count_in(fx.dir + "/x/dagger_states.txt", bench, &total_x), int64_t(0));
    CHECK_EQ(total_x, x.rounds[2].agg_states);
    // Without the key the same collection does visit held-out states (so the test has teeth),
    // and round 1 (same model in both runs) splits into added and skipped states.
    CHECK(count_in(fx.dir + "/p/dagger_states.txt", heldout, &total_p) > 0);
    CHECK(x.rounds[1].skipped_heldout > 0);
    CHECK_EQ(x.rounds[1].new_states + x.rounds[1].skipped_heldout + x.rounds[1].skipped_bench,
             p.rounds[1].new_states);
    CHECK_EQ(p.rounds[1].skipped_heldout, int64_t(0));
    CHECK_EQ(x.rounds[1].collect_valid_rate, p.rounds[1].collect_valid_rate);
}

PM_TEST(imitm1_control_trains_the_reference_steps_on_the_original_states) {
    Fixture fx("pm_imitm1_control_test");
    const KeyValues on{{"resume", "1"}, {"exclude_heldout", "1"}};
    const DaggerResult ref = run_dagger(dagger_config(fx, "ref", on), kRoot, false);
    REQUIRE(ref.rounds.size() == 3);
    KeyValues ctl = on;
    ctl["control_of"] = fx.dir + "/ref";
    const DaggerResult c = run_dagger(dagger_config(fx, "ctl", ctl), kRoot, false);
    REQUIRE(c.rounds.size() == 3);
    // Round 0 is the same training; later rounds: the same number of gradient steps, no DAgger
    // states, at most as many samples (the control's batches are full but at the end of a pass).
    CHECK_EQ(c.rounds[0].train_loss, ref.rounds[0].train_loss);
    CHECK_EQ(c.rounds[0].bench_capture_rate, ref.rounds[0].bench_capture_rate);
    for (size_t r = 1; r <= 2; r++) {
        CHECK_EQ(c.rounds[r].steps, ref.rounds[r].steps);
        CHECK(c.rounds[r].steps > 0);
        CHECK_EQ(c.rounds[r].new_states, int64_t(0));
        CHECK_EQ(c.rounds[r].agg_states, int64_t(0));
        CHECK_EQ(c.rounds[r].collect_episodes, 0);
        CHECK(c.rounds[r].samples > 0);
        CHECK(c.rounds[r].train_loss != ref.rounds[r].train_loss);
    }
    CHECK(!fs::exists(fx.dir + "/ctl/dagger_states.txt"));
    // Killed at every stop point: the same run.
    const int stops = run_killed_often(fx, "ctl_k", ctl);
    CHECK(stops >= 5);
    check_same_dagger_run(fx.dir + "/ctl", fx.dir + "/ctl_k", 2);
    // A reference that has not reached the round yet: the control stops with DaggerWaiting and
    // goes on when the row is there.
    fs::create_directories(fx.dir + "/half");
    {
        std::ifstream in(fx.dir + "/ref/dagger_log.csv");
        std::ofstream out(fx.dir + "/half/dagger_log.csv");
        std::string line;
        for (int i = 0; i < 3 && std::getline(in, line); i++) // header, rounds 0 and 1
            out << line << "\n";
        std::getline(in, line);
        out << line.substr(0, line.size() / 2); // round 2: a partial row
    }
    KeyValues late = on;
    late["control_of"] = fx.dir + "/half";
    bool waiting = false;
    try {
        run_dagger(dagger_config(fx, "ctl_w", late), kRoot, false);
    } catch (const DaggerWaiting&) {
        waiting = true;
    }
    CHECK(waiting);
    CHECK(!fs::exists(fx.dir + "/ctl_w/dagger.txt"));
    fs::copy_file(fx.dir + "/ref/dagger_log.csv", fx.dir + "/half/dagger_log.csv",
                  fs::copy_options::overwrite_existing);
    run_dagger(dagger_config(fx, "ctl_w", late), kRoot, false);
    // control_of differs (another directory, same rows), so compare the rows, not the config.
    check_same_dagger_run(fx.dir + "/ctl", fx.dir + "/ctl_w", 2);
}
