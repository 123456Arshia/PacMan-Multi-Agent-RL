// Multi-map training (trainer keys maps_file, opponent_mix, val_set; replay map index):
//   * a single-map config is bit-identical to the trainer before multi-map support (pinned
//     hashes of the 3000-step smoke run, and the degenerate one-map / one-opponent / one-line
//     multi-map config reproduces the single-map run);
//   * a three-map smoke run with an opponent mix: episode maps and opponents follow the
//     'train-map' / 'train-opp' streams, every replay batch row decodes on its own maze and its
//     observations equal a re-encoding with that maze, the n-step window never crosses maps;
//   * val_set validation equals separate evaluations (pm_eval's code path) of the snapshot.
#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "rl/evaluate.hpp"
#include "rl/obs.hpp"
#include "rl/replay.hpp"
#include "rl/trainer.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"
#include "sim/sha256.hpp"
#include "sim/startset.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

// LibTorch defines a fatal CHECK macro; the harness macros must win.
#undef CHECK
#include "harness.hpp"

using namespace pm;
namespace fs = std::filesystem;

namespace {

const std::string kRoot = PM_SOURCE_DIR;

std::string mm_tmp_dir(const std::string& name) {
    const fs::path d = fs::temp_directory_path() / "pm_test_rl_multimap" / name;
    fs::remove_all(d);
    fs::create_directories(d);
    return d.string();
}

void write_text(const std::string& path, const std::string& text) {
    std::ofstream f(path);
    f << text;
}

std::vector<std::string> file_lines(const std::string& path) {
    std::ifstream f(path);
    std::vector<std::string> out;
    std::string l;
    while (std::getline(f, l))
        out.push_back(l);
    return out;
}

TrainConfig smoke(const std::vector<std::string>& overrides) {
    KeyValues kv = load_key_values(test::data_path("configs/smoke.cfg"));
    apply_overrides(kv, overrides);
    return train_config_from(kv);
}

// Golden directory for loops_a, branch_a (the repository's golden files) and arena_pillars (no
// committed golden file: written here once, then kept in the temp directory across test runs).
std::string test_golden_dir() {
    const fs::path d = fs::temp_directory_path() / "pm_test_rl_multimap_golden";
    fs::create_directories(d);
    for (const char* name : {"loops_a", "branch_a"})
        fs::copy_file(kRoot + "/configs/p5_" + name + ".txt",
                      d / (std::string("p5_") + name + ".txt"),
                      fs::copy_options::overwrite_existing);
    const Maze arena = Maze::load(test::data_path("maps/arena_pillars.txt"));
    const std::string g = forced_table_golden_path(d.string(), arena);
    if (!fs::exists(g)) load_or_build_forced_table(arena, g, true, 2);
    return d.string();
}

template <class F> bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

// True if the rows [row0, row0 + k) of `ob` equal encode()/legal_mask() of s on m.
bool rows_match(const ObsBatch& ob, int64_t row0, const Maze& m, const State& s, int H) {
    std::vector<float> planes(kObsPlaneSize), ctx(kObsCtx);
    bool legal[kNumGhostActions];
    const float* P = ob.planes.data_ptr<float>();
    const float* C = ob.ctx.data_ptr<float>();
    const bool* L = ob.legal.data_ptr<bool>();
    for (int slot = 0; slot < s.k; slot++) {
        const int64_t row = row0 + slot;
        encode(m, s, slot, H, planes.data(), ctx.data());
        legal_mask(m, s, slot, legal);
        if (std::memcmp(planes.data(), P + row * kObsPlaneSize, sizeof(float) * kObsPlaneSize))
            return false;
        if (std::memcmp(ctx.data(), C + row * kObsCtx, sizeof(float) * kObsCtx)) return false;
        for (int a = 0; a < kNumGhostActions; a++)
            if (legal[a] != L[row * kNumGhostActions + a]) return false;
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Configuration, list files and episode draws

PM_TEST(rl_multimap_config_and_draws) {
    // opponent_mix: the weight is the last ':' field, so specs keep their own ':'.
    const auto mix = parse_opponent_mix("P5:0.5, P5eta:0.1:0.25 ,P3:0.25");
    REQUIRE(mix.size() == 3);
    CHECK_EQ(mix[0].spec, std::string("P5"));
    CHECK_EQ(mix[0].weight, 0.5);
    CHECK_EQ(mix[1].spec, std::string("P5eta:0.1"));
    CHECK_EQ(mix[1].weight, 0.25);
    CHECK_EQ(mix[2].spec, std::string("P3"));
    for (const char* bad : {"", "P5", "P5:0", "P5:-1", "P9:1", "P5eta:0.1", ":1", "P5:"})
        CHECK(throws([&] { parse_opponent_mix(bad); }));

    // The keys are parsed, validated and written to the canonical text only when set.
    const TrainConfig legacy = smoke({});
    CHECK(train_config_text(legacy).find("maps_file") == std::string::npos);
    CHECK(train_config_text(legacy).find("opponent_mix") == std::string::npos);
    CHECK(train_config_text(legacy).find("val_set") == std::string::npos);
    CHECK(train_config_text(legacy).find("table_threads") == std::string::npos);
    const TrainConfig mm =
        smoke({"maps_file=a.txt", "opponent_mix=P5:1,P3:2", "val_set=v.txt", "table_threads=2"});
    CHECK_EQ(mm.maps_file, std::string("a.txt"));
    CHECK_EQ(mm.opponent_mix, std::string("P5:1,P3:2"));
    CHECK_EQ(mm.val_set, std::string("v.txt"));
    CHECK_EQ(mm.table_threads, 2);
    CHECK_EQ(train_config_text(train_config_from(parse_key_values(train_config_text(mm)))),
             train_config_text(mm));
    CHECK(throws([] { smoke({"opponent_mix=P5"}); }));
    CHECK(throws([] { smoke({"table_threads=-1"}); }));

    // Draws: one value from Stream("train-map", seed, e) / Stream("train-opp", seed, e).
    int hist[3] = {0, 0, 0};
    for (uint64_t e = 0; e < 3000; e++) {
        Stream sm(stream_key("train-map", 7, e));
        const int want = static_cast<int>(sm.uniform(3));
        CHECK_EQ(draw_train_map(7, e, 3), want);
        hist[draw_train_opponent(7, e, mix)]++;
        Stream so(stream_key("train-opp", 7, e));
        const double u = so.uniform01();
        const int want_o = u < 0.5 ? 0 : (u < 0.75 ? 1 : 2);
        CHECK_EQ(draw_train_opponent(7, e, mix), want_o);
    }
    CHECK(hist[0] > 1350 && hist[0] < 1650); // ~1500
    CHECK(hist[1] > 600 && hist[1] < 900);   // ~750
    CHECK(hist[2] > 600 && hist[2] < 900);

    // List files: '#' comments, blank lines; entries beside the list file, absolute, bare map
    // names and repository-relative paths.
    const std::string dir = mm_tmp_dir("lists");
    fs::copy_file(kRoot + "/maps/branch_a.txt", dir + "/branch_a.txt");
    write_text(dir + "/maps.txt", "# training maps\n\nloops_a\nbranch_a.txt   # beside\n" + kRoot +
                                      "/maps/loops_b.txt\nmaps/arena_pillars.txt\n");
    const auto maps = load_map_list(dir + "/maps.txt", kRoot);
    REQUIRE(maps.size() == 4);
    CHECK_EQ(maps[0], kRoot + "/maps/loops_a.txt");
    CHECK_EQ(maps[1], dir + "/branch_a.txt");
    CHECK_EQ(maps[2], kRoot + "/maps/loops_b.txt");
    CHECK_EQ(Maze::load(maps[3]).name(), std::string("arena_pillars"));
    write_text(dir + "/empty.txt", "# nothing\n");
    CHECK(throws([&] { load_map_list(dir + "/empty.txt", kRoot); }));
    write_text(dir + "/val.txt", "# map starts opponent\nloops_a maps/starts/loops_a_val.txt P5\n"
                                 "branch_a.txt maps/starts/branch_a_test.txt P5eta:0.1\n");
    const auto vs = load_val_set(dir + "/val.txt", kRoot);
    REQUIRE(vs.size() == 2);
    CHECK_EQ(vs[0].map, kRoot + "/maps/loops_a.txt");
    CHECK_EQ(vs[0].opponent, std::string("P5"));
    CHECK_EQ(vs[1].map, dir + "/branch_a.txt");
    CHECK_EQ(vs[1].opponent, std::string("P5eta:0.1"));
    CHECK(fs::exists(vs[1].starts));
    write_text(dir + "/bad_val.txt", "loops_a maps/starts/loops_a_val.txt\n");
    CHECK(throws([&] { load_val_set(dir + "/bad_val.txt", kRoot); }));
    write_text(dir + "/bad_val2.txt", "loops_a maps/starts/loops_a_val.txt P5 extra\n");
    CHECK(throws([&] { load_val_set(dir + "/bad_val2.txt", kRoot); }));

    // A map listed twice and a missing P5 golden file stop the run before training.
    write_text(dir + "/dup.txt", "loops_a\nmaps/loops_a.txt\n");
    CHECK(throws([&] {
        train(smoke({"maps_file=" + dir + "/dup.txt", "out_dir=" + dir + "/dup_run"}), kRoot,
              false);
    }));
    write_text(dir + "/arena.txt", "loops_a\narena_pillars\n");
    fs::create_directories(dir + "/partial_golden");
    fs::copy_file(kRoot + "/configs/p5_loops_a.txt", dir + "/partial_golden/p5_loops_a.txt");
    bool missing_golden = false;
    try {
        // The golden directory has no p5_arena_pillars.txt.
        train(smoke({"maps_file=" + dir + "/arena.txt", "out_dir=" + dir + "/arena_run",
                     "golden_dir=" + dir + "/partial_golden"}),
              kRoot, false);
    } catch (const std::runtime_error& e) {
        missing_golden = std::string(e.what()).find("p5_arena_pillars") != std::string::npos;
    }
    CHECK(missing_golden);
}

// ---------------------------------------------------------------------------------------------
// Replay: map index, multi-maze batches, windows never cross maps

PM_TEST(rl_multimap_replay_map_index) {
    const Maze a = Maze::load(test::data_path("maps/loops_a.txt"));
    const Maze b = Maze::load(test::data_path("maps/branch_a.txt"));
    const int H = 100;
    // Two short episodes, the first on a (map 0), the second on b (map 1).
    Replay r(64, 2);
    Stream st(stream_key("test-mm-replay", 0, 0));
    auto play = [&](const Maze& m, int map, int steps) {
        State s = sample_start(m, 2, st);
        for (int t = 0; t < steps; t++) {
            int ga[kMaxGhosts] = {0, 0, 0, 0};
            for (int j = 0; j < 2; j++) {
                const uint8_t mask = ghost_legal(m, s.ghost[j]);
                for (int d = 0; d < 4; d++)
                    if (mask >> d & 1) {
                        ga[j] = d;
                        break;
                    }
            }
            StepResult res = step(m, s, STAY, ga, H);
            const bool last = t + 1 == steps;
            r.push(s, ga, res.reward, res.next, res.done || last, res.type, map);
            if (res.done) break;
            s = res.next;
        }
    };
    play(a, 0, 5);
    play(b, 1, 5);
    REQUIRE(r.size() >= 6);
    CHECK_EQ(r.map_index(0), 0);
    CHECK_EQ(r.map_index(r.size() - 1), 1);
    std::vector<int64_t> idx;
    for (int64_t i = 0; i < r.size(); i++)
        idx.push_back(i);
    const std::vector<const Maze*> mazes = {&a, &b};
    const JointBatch jb = build_batch(mazes, r, idx, H, NStep{3, 0.99});
    for (int64_t i = 0; i < r.size(); i++) {
        const Maze& m = *mazes[static_cast<size_t>(r.map_index(i))];
        CHECK(rows_match(jb.obs, i * 2, m, r.state(i), H));
        const int64_t last = i + jb.steps[i].item<int64_t>() - 1;
        CHECK_EQ(r.map_index(last), r.map_index(i)); // the window stops at the episode end
        CHECK(rows_match(jb.next_obs, i * 2, m, r.next_state(last), H));
    }
    // The single-maze form needs map index 0 everywhere.
    CHECK(throws([&] { build_batch(a, r, idx, H, NStep{3, 0.99}); }));
    // On map-0 entries the single-maze form and a one-maze list give identical tensors, and the
    // multi-maze rows of map 0 equal them too.
    const std::vector<int64_t> idx0 = {0, 1, 2};
    const JointBatch s1 = build_batch(a, r, idx0, H, NStep{3, 0.99});
    const JointBatch s2 = build_batch(std::vector<const Maze*>{&a}, r, idx0, H, NStep{3, 0.99});
    const JointBatch s3 = build_batch(mazes, r, idx0, H, NStep{3, 0.99});
    for (const JointBatch* o : {&s2, &s3}) {
        CHECK(torch::equal(s1.obs.planes, o->obs.planes));
        CHECK(torch::equal(s1.obs.ctx, o->obs.ctx));
        CHECK(torch::equal(s1.obs.legal, o->obs.legal));
        CHECK(torch::equal(s1.next_obs.planes, o->next_obs.planes));
        CHECK(torch::equal(s1.next_obs.legal, o->next_obs.legal));
        CHECK(torch::equal(s1.reward, o->reward));
        CHECK(torch::equal(s1.discount, o->discount));
    }
    // A window that would run from map 0 into map 1 (successor state forged to match) throws.
    Replay x(8, 2);
    State s0 = sample_start(a, 2, st);
    int ga[kMaxGhosts] = {0, 0, 0, 0};
    for (int j = 0; j < 2; j++)
        for (int d = 0; d < 4; d++)
            if (ghost_legal(a, s0.ghost[j]) >> d & 1) {
                ga[j] = d;
                break;
            }
    const StepResult r0 = step(a, s0, STAY, ga, H);
    REQUIRE(!r0.done);
    x.push(s0, ga, 0.0, r0.next, false, CaptureType::None, 0);
    x.push(r0.next, ga, 0.0, r0.next, true, CaptureType::None, 1);
    CHECK(throws([&] { build_batch(mazes, x, {0}, H, NStep{3, 0.99}); }));
    // A map index beyond the list throws.
    Replay y(4, 2);
    y.push(s0, ga, 0.0, r0.next, true, CaptureType::None, 2);
    CHECK(throws([&] { build_batch(mazes, y, {0}, H, NStep{3, 0.99}); }));
    CHECK(throws([&] { y.push(s0, ga, 0.0, r0.next, true, CaptureType::None, 70000); }));
}

// ---------------------------------------------------------------------------------------------
// Single-map backward compatibility

PM_TEST(rl_multimap_single_map_bit_identical) {
    // SHA-256 of train_log.csv and val.csv of the 3000-step smoke run (configs/smoke.cfg) per arm,
    // produced by the trainer before multi-map support (commit d329a3f) on this machine type
    // (LibTorch 2.15 CPU, 1 thread). The multi-map trainer must reproduce them byte for byte.
    struct Pin {
        const char* arm;
        const char* log;
        const char* val;
    };
    const Pin pins[] = {
        {"independent", "443e431282cca1a156227d244bcecdf3277659d15164d04ac29134973a60c615",
         "ebf21453cff1778809e5d1bc031d51c5ec5af38f3296b73ed631c841cbf49c1d"},
        {"shared", "04166ea9e9c51b14427d4529430b2c7724e73c21072119058265aa5895a52357",
         "93641efb3d5827236e017ad703f7eaa04271296aa936bd85d5dbcf4fef862273"},
        {"vdn", "6947fcf410b8f23737bd90f75e81bfbdf60429f70f6c9ef6aaf345684b018a82",
         "3027ed4a6db0b370124af2ce00d3bccfd4886ce617cb03caa2eacc2ef652176e"},
    };
    std::string vdn_dir;
    for (const Pin& p : pins) {
        const std::string out = mm_tmp_dir(std::string("legacy_") + p.arm);
        const TrainResult r =
            train(smoke({std::string("arm=") + p.arm, "out_dir=" + out}), kRoot, false);
        CHECK_EQ(r.status, std::string("OK"));
        CHECK_EQ(sha256_file(out + "/train_log.csv"), std::string(p.log));
        CHECK_EQ(sha256_file(out + "/val.csv"), std::string(p.val));
        CHECK(!fs::exists(out + "/val_detail.csv"));
        const std::string run = read_file(out + "/run.txt");
        CHECK(run.find("p5_table_hash=0a51658a") != std::string::npos);
        CHECK(run.find("train_map ") == std::string::npos);
        if (std::string(p.arm) == "vdn") vdn_dir = out;
    }

    // The degenerate multi-map config (one map in maps_file, a one-entry opponent_mix, a one-line
    // val_set equal to the val_file validation) draws only the new streams, so the training log is
    // the same and the validation capture rates equal the single-map ones.
    const std::string dir = mm_tmp_dir("degenerate");
    write_text(dir + "/maps.txt", "loops_a\n");
    write_text(dir + "/val.txt", "loops_a maps/starts/loops_a_val.txt P5\n");
    const std::string out = dir + "/run";
    const TrainResult r =
        train(smoke({"arm=vdn", "out_dir=" + out, "maps_file=" + dir + "/maps.txt",
                     "opponent_mix=P5:1", "val_set=" + dir + "/val.txt"}),
              kRoot, false);
    CHECK_EQ(r.status, std::string("OK"));
    CHECK_EQ(read_file(out + "/train_log.csv"), read_file(vdn_dir + "/train_log.csv"));
    const auto a = file_lines(vdn_dir + "/val.csv"), b = file_lines(out + "/val.csv");
    REQUIRE(a.size() == b.size());
    CHECK_EQ(b[0], a[0] + ",capture_L1");
    for (size_t i = 1; i < a.size(); i++) {
        // Same row; the multi-map row appends the one line's capture rate.
        const std::string prefix = b[i].substr(0, a[i].size());
        CHECK_EQ(prefix, a[i]);
    }
    CHECK_EQ(file_lines(out + "/val_detail.csv").size(), a.size());
    const std::string run = read_file(out + "/run.txt");
    CHECK(run.find("train_map 0=") != std::string::npos);
    CHECK(run.find("p5_table_hash=0a51658a") != std::string::npos);
}

// ---------------------------------------------------------------------------------------------
// Three-map smoke run with an opponent mix and a val_set

PM_TEST(rl_multimap_smoke_three_maps) {
    const std::string golden = test_golden_dir();
    const std::string dir = mm_tmp_dir("three");
    fs::copy_file(kRoot + "/maps/branch_a.txt", dir + "/branch_a.txt");
    write_text(dir + "/maps.txt",
               "# three training maps\nloops_a\nbranch_a.txt\nmaps/arena_pillars.txt\n");
    write_text(dir + "/val.txt", "loops_a maps/starts/loops_a_val.txt P5\n"
                                 "branch_a.txt maps/starts/branch_a_test.txt P3\n"
                                 "maps/loops_a.txt maps/starts/loops_a_test.txt P5eta:0.1\n");
    const std::string out = dir + "/run";
    const uint64_t seed = 3;
    const TrainConfig cfg =
        smoke({"arm=shared", "seed=" + std::to_string(seed), "out_dir=" + out,
               "maps_file=" + dir + "/maps.txt", "opponent_mix=P5:0.5,P3:0.5",
               "val_set=" + dir + "/val.txt", "val_every=1500", "val_limit=25",
               "golden_dir=" + golden, "table_threads=2",
               "exclude_starts=maps/starts/loops_a_val.txt,maps/starts/loops_a_test.txt,"
               "maps/starts/branch_a_test.txt"});

    const Maze ma = Maze::load(test::data_path("maps/loops_a.txt"));
    const Maze mb = Maze::load(test::data_path("maps/branch_a.txt"));
    const Maze mc = Maze::load(test::data_path("maps/arena_pillars.txt"));
    const std::vector<const Maze*> expect = {&ma, &mb, &mc};
    std::vector<StartExclusion> excl(3);
    excl[0].add(StartSet::load(test::data_path("maps/starts/loops_a_val.txt"), ma));
    excl[0].add(StartSet::load(test::data_path("maps/starts/loops_a_test.txt"), ma));
    excl[1].add(StartSet::load(test::data_path("maps/starts/branch_a_test.txt"), mb));

    int64_t episodes_seen = 0;
    bool draws_ok = true, starts_ok = true;
    std::vector<int64_t> map_count(3, 0), opp_count(2, 0);
    TrainHooks hooks;
    hooks.on_episode = [&](int64_t e, int map, int opp, const State& s) {
        if (e != episodes_seen) draws_ok = false;
        episodes_seen++;
        Stream sm(stream_key("train-map", seed, static_cast<uint64_t>(e)));
        Stream so(stream_key("train-opp", seed, static_cast<uint64_t>(e)));
        if (map != static_cast<int>(sm.uniform(3))) draws_ok = false;
        if (opp != (so.uniform01() < 0.5 ? 0 : 1)) draws_ok = false;
        const Maze& m = *expect[static_cast<size_t>(map)];
        const State want = draw_training_start(m, 2, seed, static_cast<uint64_t>(e),
                                               excl[static_cast<size_t>(map)]);
        if (want.pac != s.pac || want.ghost != s.ghost || s.t != 0 ||
            excl[static_cast<size_t>(map)].contains(s))
            starts_ok = false;
        map_count[static_cast<size_t>(map)]++;
        opp_count[static_cast<size_t>(opp)]++;
    };
    int64_t batches = 0, mixed_batches = 0, bad_maze_list = 0, bad_transition = 0, bad_obs = 0,
            bad_next = 0, crossing = 0;
    std::set<int> maps_in_batches;
    hooks.on_batch = [&](const Replay& rp, const std::vector<int64_t>& idx, const JointBatch& jb,
                         const std::vector<const Maze*>& mazes) {
        batches++;
        if (mazes.size() != 3) {
            bad_maze_list++;
            return;
        }
        for (size_t t = 0; t < 3; t++)
            if (mazes[t]->file_sha256() != expect[t]->file_sha256()) bad_maze_list++;
        std::set<int> seen;
        const int64_t* steps = jb.steps.data_ptr<int64_t>();
        for (size_t b = 0; b < idx.size(); b++) {
            const int64_t i = idx[b];
            const ReplayEntry& e = rp.at(i);
            seen.insert(e.map);
            maps_in_batches.insert(e.map);
            const Maze& m = *expect[e.map];
            // The stored transition is a legal move on this maze (cell ids of another maze would
            // not be neighbours).
            for (int j = 0; j < 2; j++)
                if (m.neighbor(e.ghost[j], e.act[j]) != e.ghost2[j]) bad_transition++;
            bool pac_ok = e.pac2 == e.pac;
            for (int d = 0; d < 4; d++)
                pac_ok = pac_ok || m.neighbor(e.pac, d) == e.pac2;
            if (!pac_ok) bad_transition++;
            if (!rows_match(jb.obs, static_cast<int64_t>(b) * 2, m, rp.state(i), cfg.H)) bad_obs++;
            const int64_t last = (i + steps[b] - 1) % rp.capacity();
            for (int64_t q = 0; q < steps[b]; q++)
                if (rp.at((i + q) % rp.capacity()).map != e.map) crossing++;
            if (!rows_match(jb.next_obs, static_cast<int64_t>(b) * 2, m, rp.next_state(last),
                            cfg.H))
                bad_next++;
        }
        if (seen.size() > 1) mixed_batches++;
    };

    const TrainResult r = train(cfg, kRoot, false, false, &hooks);
    CHECK_EQ(r.status, std::string("OK"));
    CHECK_EQ(r.joint_steps, int64_t{3000});
    CHECK_EQ(r.updates, int64_t{(3000 - 500) / 4});
    CHECK(draws_ok);
    CHECK(starts_ok);
    CHECK_EQ(episodes_seen, r.episodes + 1); // the last episode is unfinished
    for (int t = 0; t < 3; t++) {
        CHECK(map_count[static_cast<size_t>(t)] > 0);
        CHECK(r.map_episodes[static_cast<size_t>(t)] > 0);
    }
    CHECK(opp_count[0] > 0 && opp_count[1] > 0);
    int64_t sum = 0, caps = 0;
    for (size_t t = 0; t < 3; t++) {
        sum += r.map_episodes[t];
        caps += r.map_captures[t];
    }
    CHECK_EQ(sum, r.episodes);
    CHECK_EQ(caps, r.captures);
    CHECK_EQ(r.opp_episodes[0] + r.opp_episodes[1], r.episodes);
    CHECK_EQ(batches, r.updates);
    CHECK_EQ(bad_maze_list, int64_t{0});
    CHECK_EQ(bad_transition, int64_t{0});
    CHECK_EQ(bad_obs, int64_t{0});
    CHECK_EQ(bad_next, int64_t{0});
    CHECK_EQ(crossing, int64_t{0});
    CHECK_EQ(maps_in_batches.size(), size_t{3});
    CHECK(mixed_batches > 0);

    // Outputs.
    const std::string run = read_file(out + "/run.txt");
    for (const Maze* m : expect)
        CHECK(run.find("sha256=" + m->file_sha256()) != std::string::npos);
    for (const char* s : {"train_map 0=", "train_map 2=", "opponent_mix=P5:0.5,P3:0.5",
                          "train_opponent 1=P3 weight=0.5 probability=0.5",
                          "val_set=", "val_line 3=", "p5_tables_loaded=", "train-map, train-opp",
                          "exclude_sha256 maps/starts/branch_a_test.txt=",
                          "(training map branch_a)", "status=OK", "maps_file="})
        CHECK(run.find(s) != std::string::npos);
    const auto val = file_lines(out + "/val.csv");
    REQUIRE(val.size() == 3);
    CHECK(val[0].find(",snapshot,capture_L1,capture_L2,capture_L3") != std::string::npos);
    CHECK_EQ(file_lines(out + "/val_detail.csv").size(), size_t{1 + 2 * 3});
    REQUIRE(r.val.size() == 2);
    for (const ValRow& row : r.val) {
        REQUIRE(row.line_capture.size() == 3);
        CHECK_EQ(row.episodes, 75);
        CHECK_EQ(row.capture_rate,
                 (row.line_capture[0] + row.line_capture[1] + row.line_capture[2]) / 3.0);
        CHECK_EQ(row.rmst, (row.line_rmst[0] + row.line_rmst[1] + row.line_rmst[2]) / 3.0);
    }

    // val_set validation = separate evaluations of the last snapshot, line by line, exactly as
    // pm_eval runs them (maze, start set, golden-checked P5 table, make_pacman,
    // make_eval_policy("snapshot:..."), evaluate with --limit 25 --seed 0 --eps 0).
    const auto lines = load_val_set(dir + "/val.txt", kRoot);
    REQUIRE(lines.size() == 3);
    double mean = 0.0;
    for (size_t l = 0; l < lines.size(); l++) {
        const Maze m = Maze::load(lines[l].map);
        const StartSet ss = StartSet::load(lines[l].starts, m);
        std::shared_ptr<const ForcedTable> table;
        if (parse_pacman_spec(lines[l].opponent).needs_table())
            table = load_or_build_forced_table(m, forced_table_golden_path(golden, m), false);
        auto pac = make_pacman(lines[l].opponent, m, table);
        auto pol = make_eval_policy("snapshot:" + out + "/snap_3000.pt", 2, 100);
        EvalOptions opt;
        opt.limit = 25;
        const EvalResult er = evaluate(m, *pac, *pol, ss, opt);
        CHECK_EQ(er.summary.capture_rate, r.val.back().line_capture[l]);
        CHECK_EQ(er.summary.rmst, r.val.back().line_rmst[l]);
        mean += er.summary.capture_rate;
    }
    CHECK_EQ(mean / 3.0, r.val.back().capture_rate);

    // Same seed, same run: multi-map training is deterministic.
    const std::string out2 = dir + "/run2";
    TrainConfig c2 = cfg;
    c2.out_dir = out2;
    c2.steps = 1500;
    train(c2, kRoot, false);
    const auto la = file_lines(out + "/train_log.csv"), lb = file_lines(out2 + "/train_log.csv");
    REQUIRE(lb.size() == 7);
    for (size_t i = 0; i < lb.size(); i++)
        CHECK_EQ(lb[i], la[i]);
}
