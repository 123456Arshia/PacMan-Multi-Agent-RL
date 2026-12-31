// Opponent curriculum (trainer key opponent_schedule):
//   * parsing: valid schedules, first start not 0, non-increasing starts, bad mixes, empty
//     segments, and opponent_schedule together with opponent_mix are errors;
//   * a one-segment schedule '0=<mix>' is bit-identical to opponent_mix=<mix> (train_log.csv,
//     val.csv, every episode's map / opponent / start);
//   * a two-segment schedule switches at the right episode boundary: an episode uses the segment
//     in force at the joint step at which it begins (checked against the replay: the recorded
//     start step holds a t = 0 state), and run.txt / TrainResult count the episodes per segment;
//     an episode beginning exactly at a segment start uses the new segment (H = 1 run);
//   * with mixed segments, each episode's opponent is the opponent_mix draw on its segment's mix.
#include "rl/replay.hpp"
#include "rl/trainer.hpp"
#include "sim/game.hpp"
#include "sim/rng.hpp"
#include "sim/sha256.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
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

std::string cur_tmp_dir(const std::string& name) {
    const fs::path d = fs::temp_directory_path() / "pm_test_rl_curriculum" / name;
    fs::remove_all(d);
    fs::create_directories(d);
    return d.string();
}

TrainConfig smoke(const std::vector<std::string>& overrides) {
    KeyValues kv = load_key_values(test::data_path("configs/smoke.cfg"));
    apply_overrides(kv, overrides);
    return train_config_from(kv);
}

template <class F> bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

bool contains(const std::string& text, const std::string& what) {
    return text.find(what) != std::string::npos;
}

struct EpisodeRec {
    int64_t episode = 0, start_step = -1;
    int segment = -2, map = -1, opponent = -1;
    State start;
};

// Hooks that record every episode (on_episode_segment + on_episode).
TrainHooks recording_hooks(std::vector<EpisodeRec>& recs) {
    TrainHooks h;
    h.on_episode_segment = [&recs](int64_t e, int64_t start_step, int segment) {
        EpisodeRec r;
        r.episode = e;
        r.start_step = start_step;
        r.segment = segment;
        recs.push_back(r);
    };
    h.on_episode = [&recs](int64_t e, int map, int opp, const State& s) {
        if (recs.empty() || recs.back().episode != e) {
            EpisodeRec r;
            r.episode = e;
            recs.push_back(r);
        }
        recs.back().map = map;
        recs.back().opponent = opp;
        recs.back().start = s;
    };
    return h;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Parsing and configuration

PM_TEST(rl_curriculum_parse) {
    const auto sch = parse_opponent_schedule(
        "0=P1:1; 300000 = P1:0.5,P5eta:0.1:0.5 ;700000=P5:0.5,P5eta:0.1:0.25,P3:0.25");
    REQUIRE(sch.size() == 3);
    CHECK_EQ(sch[0].start, int64_t{0});
    CHECK_EQ(sch[1].start, int64_t{300000});
    CHECK_EQ(sch[2].start, int64_t{700000});
    CHECK_EQ(sch[0].mix_text, std::string("P1:1"));
    CHECK_EQ(sch[1].mix_text, std::string("P1:0.5,P5eta:0.1:0.5"));
    REQUIRE(sch[0].mix.size() == 1);
    CHECK_EQ(sch[0].mix[0].spec, std::string("P1"));
    REQUIRE(sch[1].mix.size() == 2);
    CHECK_EQ(sch[1].mix[1].spec, std::string("P5eta:0.1"));
    CHECK_EQ(sch[1].mix[1].weight, 0.5);
    REQUIRE(sch[2].mix.size() == 3);
    CHECK_EQ(sch[2].mix[2].spec, std::string("P3"));
    CHECK_EQ(sch[2].mix[2].weight, 0.25);
    // Each segment's mix is exactly parse_opponent_mix of its text.
    for (const auto& seg : sch) {
        const auto m = parse_opponent_mix(seg.mix_text);
        REQUIRE(m.size() == seg.mix.size());
        for (size_t i = 0; i < m.size(); i++) {
            CHECK_EQ(m[i].spec, seg.mix[i].spec);
            CHECK_EQ(m[i].weight, seg.mix[i].weight);
        }
    }
    // Piecewise constant: the last segment with start <= j.
    CHECK_EQ(schedule_segment(sch, 0), 0);
    CHECK_EQ(schedule_segment(sch, 299999), 0);
    CHECK_EQ(schedule_segment(sch, 300000), 1);
    CHECK_EQ(schedule_segment(sch, 699999), 1);
    CHECK_EQ(schedule_segment(sch, 700000), 2);
    CHECK_EQ(schedule_segment(sch, int64_t{1} << 40), 2);
    CHECK_EQ(parse_opponent_schedule("0=P3:1").size(), size_t{1});
    // Whitespace inside a mix is accepted and dropped from mix_text (run.txt prints it as one
    // space-separated token).
    const auto ws = parse_opponent_schedule("0=P1:0.5, P3 : 0.5 ;10= P5eta:0.1 :1");
    REQUIRE(ws.size() == 2);
    CHECK_EQ(ws[0].mix_text, std::string("P1:0.5,P3:0.5"));
    CHECK_EQ(ws[1].mix_text, std::string("P5eta:0.1:1"));
    REQUIRE(ws[0].mix.size() == 2);
    CHECK_EQ(ws[0].mix[1].spec, std::string("P3"));
    CHECK_EQ(ws[0].mix[1].weight, 0.5);
    CHECK_EQ(ws[1].mix[0].spec, std::string("P5eta:0.1"));
    CHECK_EQ(parse_opponent_schedule("0=P1:1;3e5=P3:1")[1].start, int64_t{300000});

    for (const char* bad : {
             "",                          // empty
             "5=P1:1",                    // first start not 0
             "-1=P1:1",                   // negative / not 0
             "=P1:1",                     // no start
             "P1:1",                      // no '='
             "x=P1:1",                    // bad start
             "0=P1:1;0=P3:1",             // equal starts
             "0=P1:1;2000=P3:1;1000=P1:1", // decreasing
             "0=P1:1;2000=P3:1;2000=P1:1", // equal later starts
             "0=P1:1;2000.5=P3:1",        // non-integer start
             "0=P1:1;",                   // empty trailing segment
             "0=P1:1;;10=P3:1",           // empty middle segment
             "0=",                        // empty mix
             "0=P1",                      // mix entry without weight
             "0=P9:1",                    // bad spec
             "0=P1:0",                    // weight not > 0
             "0=P1:0. 5",                 // space inside a weight (opponent_mix rejects it)
             "0=P1:1;10=P5eta:0.1",       // P5eta without a weight
         })
        CHECK(throws([&] { parse_opponent_schedule(bad); }));

    // Config: parsed and validated, written to the canonical text only when set.
    const TrainConfig plain = smoke({});
    CHECK(plain.opponent_schedule.empty());
    CHECK(!contains(train_config_text(plain), "opponent_schedule"));
    const TrainConfig c = smoke({"opponent_schedule=0=P1:1;2000=P5:0.5,P3:0.5"});
    CHECK_EQ(c.opponent_schedule, std::string("0=P1:1;2000=P5:0.5,P3:0.5"));
    CHECK(contains(train_config_text(c), "\nopponent_schedule=0=P1:1;2000=P5:0.5,P3:0.5\n"));
    CHECK_EQ(train_config_text(train_config_from(parse_key_values(train_config_text(c)))),
             train_config_text(c));
    CHECK(throws([] { smoke({"opponent_schedule=5=P1:1"}); }));
    CHECK(throws([] { smoke({"opponent_schedule=0=P1:1;0=P3:1"}); }));
    CHECK(throws([] { smoke({"opponent_schedule=0=P1:1;10=P7:1"}); }));
    // Both keys: an error, in the config and in train() (a TrainConfig built by hand).
    CHECK(throws([] { smoke({"opponent_schedule=0=P1:1", "opponent_mix=P1:1"}); }));
    TrainConfig both = smoke({"opponent_schedule=0=P1:1"});
    both.opponent_mix = "P3:1";
    both.out_dir = cur_tmp_dir("both");
    CHECK(throws([&] { train(both, kRoot, false); }));
    CHECK(run_outputs_in(both.out_dir).empty());
}

// ---------------------------------------------------------------------------------------------
// A one-segment schedule is opponent_mix

PM_TEST(rl_curriculum_one_segment_equals_mix) {
    const std::string mix = "P5:0.5,P3:0.25,P1:0.25";
    const std::vector<std::string> common = {"arm=vdn", "seed=5", "val_every=1500",
                                             "val_limit=40"};
    auto cfg_with = [&](const std::string& extra, const std::string& out) {
        std::vector<std::string> o = common;
        o.push_back(extra);
        o.push_back("out_dir=" + out);
        return smoke(o);
    };
    const std::string out_mix = cur_tmp_dir("one_mix");
    const std::string out_sch = cur_tmp_dir("one_schedule");
    std::vector<EpisodeRec> rec_mix, rec_sch;
    const TrainHooks h_mix = recording_hooks(rec_mix);
    const TrainHooks h_sch = recording_hooks(rec_sch);
    const TrainResult a =
        train(cfg_with("opponent_mix=" + mix, out_mix), kRoot, false, false, &h_mix);
    const TrainResult b =
        train(cfg_with("opponent_schedule=0=" + mix, out_sch), kRoot, false, false, &h_sch);
    CHECK_EQ(a.status, std::string("OK"));
    CHECK_EQ(b.status, std::string("OK"));
    CHECK_EQ(sha256_file(out_sch + "/train_log.csv"), sha256_file(out_mix + "/train_log.csv"));
    CHECK_EQ(sha256_file(out_sch + "/val.csv"), sha256_file(out_mix + "/val.csv"));
    CHECK_EQ(a.episodes, b.episodes);
    CHECK_EQ(a.captures, b.captures);
    CHECK_EQ(a.updates, b.updates);
    REQUIRE(a.opp_episodes.size() == 3 && b.opp_episodes.size() == 3);
    for (size_t o = 0; o < 3; o++) {
        CHECK_EQ(a.opp_episodes[o], b.opp_episodes[o]);
        CHECK(a.opp_episodes[o] > 0);
    }
    REQUIRE(a.val.size() == b.val.size());
    for (size_t i = 0; i < a.val.size(); i++)
        CHECK_EQ(a.val[i].capture_rate, b.val[i].capture_rate);
    REQUIRE(rec_mix.size() == rec_sch.size());
    bool same = true;
    for (size_t i = 0; i < rec_mix.size(); i++) {
        const EpisodeRec &x = rec_mix[i], &y = rec_sch[i];
        if (x.map != y.map || x.opponent != y.opponent || x.start_step != y.start_step ||
            x.start.pac != y.start.pac || x.start.ghost != y.start.ghost)
            same = false;
        if (x.segment != -1 || y.segment != 0) same = false;
    }
    CHECK(same);

    // run.txt: the schedule, its one segment and the per-entry counts.
    REQUIRE(b.segment_episodes.size() == 1 && b.segment_episodes[0].size() == 3);
    for (size_t o = 0; o < 3; o++)
        CHECK_EQ(b.segment_episodes[0][o], a.opp_episodes[o]);
    const std::string run = read_file(out_sch + "/run.txt");
    for (const std::string& s :
         {std::string("opponent_mix=-\n"), "opponent_schedule=0=" + mix + "\n",
          std::string("schedule_segments=1"),
          "schedule_segment 0 start=0 end=- mix=" + mix + " episodes=" +
              std::to_string(b.episodes) + " captures=" + std::to_string(b.captures) + "\n",
          "schedule_opponent 0.1=P3 weight=0.25 probability=0.25 episodes=" +
              std::to_string(b.segment_episodes[0][1]),
          "train_opponent 2=P1 segments=0 episodes=" + std::to_string(b.opp_episodes[2]) + "\n",
          std::string("train-opp")})
        CHECK(contains(run, s));
    const std::string run_mix = read_file(out_mix + "/run.txt");
    CHECK(!contains(run_mix, "schedule"));
    CHECK(contains(run_mix, "train_opponent 1=P3 weight=0.25 probability=0.25"));
}

// ---------------------------------------------------------------------------------------------
// Two segments: the switch happens at the episode boundary

PM_TEST(rl_curriculum_switch_at_episode_boundary) {
    const int H = 20;
    const int64_t boundary = 2000, steps = 3000;
    const std::string out = cur_tmp_dir("switch");
    const TrainConfig cfg =
        smoke({"arm=shared", "seed=11", "H=" + std::to_string(H), "steps=" + std::to_string(steps),
               "val_every=0", "opponent_schedule=0=P1:1;" + std::to_string(boundary) + "=P3:1",
               "out_dir=" + out});
    std::vector<EpisodeRec> recs;
    TrainHooks hooks = recording_hooks(recs);
    // Every replay entry is kept (replay > steps), so entry i is joint step i: the step at which
    // an episode begins must hold that episode's t = 0 start state.
    int64_t starts_checked = 0, bad_starts = 0;
    hooks.on_batch = [&](const Replay& rp, const std::vector<int64_t>&, const JointBatch&,
                         const std::vector<const Maze*>&) {
        for (const EpisodeRec& r : recs) {
            if (r.start_step >= rp.size() || r.start_step < starts_checked) continue;
            const State s = rp.state(r.start_step);
            if (s.t != 0 || s.pac != r.start.pac || s.ghost != r.start.ghost) bad_starts++;
            // The step before is the previous episode's last (done) transition.
            if (r.start_step > 0 && !rp.at(r.start_step - 1).done) bad_starts++;
            starts_checked = r.start_step + 1;
        }
    };
    const TrainResult r = train(cfg, kRoot, false, false, &hooks);
    CHECK_EQ(r.status, std::string("OK"));
    REQUIRE(static_cast<int64_t>(recs.size()) == r.episodes + 1); // the last one is unfinished
    CHECK_EQ(bad_starts, int64_t{0});
    CHECK(starts_checked > boundary);

    int64_t before = 0, after = 0, crossing = 0, at_boundary = 0;
    bool ok = recs.front().start_step == 0;
    for (size_t i = 0; i < recs.size(); i++) {
        const EpisodeRec& e = recs[i];
        const int want = e.start_step < boundary ? 0 : 1;
        // Distinct specs in order of first appearance: P1 = 0, P3 = 1.
        if (e.segment != want || e.opponent != want) ok = false;
        if (i > 0) {
            const int64_t len = e.start_step - recs[i - 1].start_step;
            if (len < 1 || len > H) ok = false;
        }
        if (i + 1 < recs.size()) {
            (want == 0 ? before : after)++;
            if (e.start_step < boundary && recs[i + 1].start_step > boundary) crossing++;
        }
        if (e.start_step == boundary) at_boundary++;
    }
    CHECK(ok);
    CHECK(before > 0 && after > 0);
    // Exactly one episode either straddles the boundary (it began before it, so it keeps P1:
    // checked above) or begins exactly at it.
    CHECK_EQ(crossing + at_boundary, int64_t{1});
    std::fprintf(stderr, "  boundary episode: %s\n", crossing ? "straddles 2000" : "starts at 2000");

    REQUIRE(r.segment_episodes.size() == 2);
    CHECK_EQ(r.segment_episodes[0][0], before);
    CHECK_EQ(r.segment_episodes[1][0], after);
    CHECK_EQ(r.opp_episodes[0], before);
    CHECK_EQ(r.opp_episodes[1], after);
    CHECK_EQ(r.segment_captures[0][0] + r.segment_captures[1][0], r.captures);
    const std::string run = read_file(out + "/run.txt");
    for (const std::string& s :
         {"schedule_segment 0 start=0 end=2000 mix=P1:1 episodes=" + std::to_string(before),
          "schedule_segment 1 start=2000 end=- mix=P3:1 episodes=" + std::to_string(after),
          "schedule_opponent 0.0=P1 weight=1 probability=1 episodes=" + std::to_string(before),
          "schedule_opponent 1.0=P3 weight=1 probability=1 episodes=" + std::to_string(after),
          "train_opponent 0=P1 segments=0 episodes=" + std::to_string(before) + "\n",
          "train_opponent 1=P3 segments=1 episodes=" + std::to_string(after) + "\n",
          std::string("schedule_segments=2")})
        CHECK(contains(run, s));
    // Every run.txt line of the schedule is plain key=value tokens.
    {
        std::istringstream rs(run);
        std::string line;
        int seen = 0;
        while (std::getline(rs, line)) {
            if (line.rfind("schedule_segments=", 0) == 0) {
                CHECK_EQ(line, std::string("schedule_segments=2"));
                seen++;
            }
        }
        CHECK_EQ(seen, 1);
    }
    // train_log.csv keeps its columns.
    std::ifstream lf(out + "/train_log.csv");
    std::string header;
    std::getline(lf, header);
    CHECK_EQ(header, std::string("joint_step,episodes,updates,captures_last1000,episodes_last1000,"
                                 "epsilon,loss,fitted_min,fitted_max,fitted_mean,grad_norm_max,"
                                 "replay_size,replay_captures,util_min,util_max,util_slot_diff"));
}

// An episode beginning exactly at a segment start uses the new segment (start <= joint step).
// With H = 1 every joint step begins an episode, so episode e begins at joint step e and the
// boundary is always hit exactly. The run also puts a space inside a mix and checks the run.txt
// mix= token.
PM_TEST(rl_curriculum_switch_exactly_at_boundary) {
    const int64_t boundary = 200, steps = 400;
    const std::string out = cur_tmp_dir("switch_exact");
    const TrainConfig cfg = smoke({"arm=shared", "seed=3", "H=1", "nstep=1",
                                   "steps=" + std::to_string(steps), "warmup=100", "val_every=0",
                                   "opponent_schedule=0=P1:1;" + std::to_string(boundary) +
                                       "=P3:0.5, P1:0.5",
                                   "out_dir=" + out});
    std::vector<EpisodeRec> recs;
    const TrainHooks hooks = recording_hooks(recs);
    const TrainResult r = train(cfg, kRoot, false, false, &hooks);
    CHECK_EQ(r.status, std::string("OK"));
    REQUIRE(static_cast<int64_t>(recs.size()) >= steps);
    const auto sch = parse_opponent_schedule(cfg.opponent_schedule);
    bool ok = true;
    int64_t hit = 0;
    for (const EpisodeRec& e : recs) {
        if (e.start_step != e.episode) ok = false;
        const int want = e.start_step < boundary ? 0 : 1;
        if (e.segment != want) ok = false;
        // Distinct specs in order of first appearance: P1 = 0, P3 = 1; segment 1 is P3, P1.
        const int entry = draw_train_opponent(cfg.seed, static_cast<uint64_t>(e.episode),
                                              sch[static_cast<size_t>(want)].mix);
        const int opp = want == 0 ? 0 : (entry == 0 ? 1 : 0);
        if (e.opponent != opp) ok = false;
        if (e.start_step == boundary - 1 && e.segment != 0) ok = false;
        if (e.start_step == boundary) {
            hit++;
            if (e.segment != 1) ok = false;
        }
    }
    CHECK(ok);
    CHECK_EQ(hit, int64_t{1});
    REQUIRE(r.segment_episodes.size() == 2);
    CHECK_EQ(r.segment_episodes[0][0], boundary);
    CHECK(r.segment_episodes[1][0] > 0 && r.segment_episodes[1][1] > 0);
    const std::string run = read_file(out + "/run.txt");
    CHECK(contains(run, "schedule_segment 0 start=0 end=" + std::to_string(boundary) +
                            " mix=P1:1 episodes=" + std::to_string(boundary) + " "));
    CHECK(contains(run, "schedule_segment 1 start=" + std::to_string(boundary) +
                            " end=- mix=P3:0.5,P1:0.5 episodes="));
}

// ---------------------------------------------------------------------------------------------
// Mixed segments: the opponent_mix draw on the segment's mix, specs shared across segments

PM_TEST(rl_curriculum_mixed_segments) {
    const uint64_t seed = 4;
    const std::string schedule = "0=P1:0.5,P3:0.5;1200=P3:0.3,P5:0.7;2400=P5:1,P1:1";
    const std::string out = cur_tmp_dir("mixed");
    const TrainConfig cfg = smoke({"arm=independent", "seed=" + std::to_string(seed),
                                   "steps=3000", "val_every=0", "opponent_schedule=" + schedule,
                                   "out_dir=" + out});
    const auto sch = parse_opponent_schedule(schedule);
    // Distinct specs in order of first appearance: P1 = 0, P3 = 1, P5 = 2.
    const std::vector<std::vector<int>> to_union = {{0, 1}, {1, 2}, {2, 0}};
    std::vector<EpisodeRec> recs;
    const TrainHooks hooks = recording_hooks(recs);
    const TrainResult r = train(cfg, kRoot, false, false, &hooks);
    CHECK_EQ(r.status, std::string("OK"));
    bool ok = true;
    std::vector<int> seg_seen(3, 0);
    std::vector<std::vector<int64_t>> counts = {{0, 0}, {0, 0}, {0, 0}};
    for (size_t i = 0; i < recs.size(); i++) {
        const EpisodeRec& e = recs[i];
        const int g = schedule_segment(sch, e.start_step);
        if (e.segment != g) ok = false;
        const int entry =
            draw_train_opponent(seed, static_cast<uint64_t>(e.episode), sch[static_cast<size_t>(g)].mix);
        if (e.opponent != to_union[static_cast<size_t>(g)][static_cast<size_t>(entry)]) ok = false;
        seg_seen[static_cast<size_t>(g)]++;
        if (i + 1 < recs.size()) counts[static_cast<size_t>(g)][static_cast<size_t>(entry)]++;
    }
    CHECK(ok);
    for (int g = 0; g < 3; g++)
        CHECK(seg_seen[static_cast<size_t>(g)] > 0);
    // Keep the start == boundary case covered here too (with H = 100 and these seeds, episodes
    // begin exactly at 1200 and 2400; if a change to the config loses that, this fails).
    int64_t at_start = 0;
    for (const EpisodeRec& e : recs)
        for (size_t g = 1; g < sch.size(); g++)
            if (e.start_step == sch[g].start) {
                at_start++;
                if (e.segment != static_cast<int>(g)) ok = false;
            }
    CHECK(at_start >= 1);
    CHECK(ok);
    REQUIRE(r.segment_episodes.size() == 3);
    for (size_t g = 0; g < 3; g++)
        for (size_t i = 0; i < 2; i++)
            CHECK_EQ(r.segment_episodes[g][i], counts[g][i]);
    REQUIRE(r.opp_episodes.size() == 3);
    CHECK_EQ(r.opp_episodes[0], counts[0][0] + counts[2][1]);
    CHECK_EQ(r.opp_episodes[1], counts[0][1] + counts[1][0]);
    CHECK_EQ(r.opp_episodes[2], counts[1][1] + counts[2][0]);
    const std::string run = read_file(out + "/run.txt");
    for (const char* s : {"train_opponent 0=P1 segments=0,2 ", "train_opponent 1=P3 segments=0,1 ",
                          "train_opponent 2=P5 segments=1,2 ",
                          "schedule_segment 1 start=1200 end=2400 mix=P3:0.3,P5:0.7 ",
                          "schedule_opponent 1.1=P5 weight=0.7 probability=0.7 ",
                          "schedule_opponent 2.1=P1 weight=1 probability=0.5 "})
        CHECK(contains(run, s));
}
