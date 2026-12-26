// Trainer, evaluator and traces: smoke training per arm, determinism and prefix property,
// divergence stop, the evaluator reproducing pm_baselines' heuristic episodes, snapshot
// evaluation matching the trainer's validation, cooperation measures, trace replay.
#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "rl/evaluate.hpp"
#include "rl/learner.hpp"
#include "rl/replay.hpp"
#include "rl/trainer.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"
#include "sim/sha256.hpp"
#include "sim/startset.hpp"
#include "sim/trace.hpp"

#include <torch/torch.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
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
    const fs::path d = fs::temp_directory_path() / "pm_test_rl_train" / name;
    fs::remove_all(d);
    fs::create_directories(d);
    return d.string();
}

Maze loops_a() {
    return Maze::load(test::data_path("maps/loops_a.txt"));
}

std::shared_ptr<const ForcedTable> p5_table(const Maze& m) {
    return load_or_build_forced_table(m, forced_table_golden_path(kRoot + "/configs", m), false);
}

TrainConfig smoke_config(const std::string& arm, const std::string& out) {
    KeyValues kv = load_key_values(test::data_path("configs/smoke.cfg"));
    apply_overrides(kv, {"arm=" + arm, "out_dir=" + out});
    return train_config_from(kv);
}

std::vector<std::string> lines_of(const std::string& path) {
    std::ifstream f(path);
    std::vector<std::string> out;
    std::string l;
    while (std::getline(f, l))
        out.push_back(l);
    return out;
}

// pm_baselines' episode loop, verbatim apart from names (src/app/pm_baselines.cpp run_episode).
struct RefEpisode {
    bool captured = false;
    int T = 0;
    CaptureType type = CaptureType::None;
};
RefEpisode baselines_episode(const Maze& m, PacmanPolicy& pac, GhostTeamPolicy& team,
                             const State& start, uint64_t seed, int start_id, int H) {
    Stream rng(stream_key("eval-ties", seed, static_cast<uint64_t>(start_id)));
    State s = start;
    s.t = 0;
    RefEpisode e;
    while (true) {
        const int pa = pac.act(m, s, rng);
        int ga[kMaxGhosts] = {0, 0, 0, 0};
        team.act(m, s, rng, ga);
        const StepResult r = step(m, s, pa, ga, H);
        s = r.next;
        if (r.done) {
            e.captured = r.captured;
            e.T = s.t;
            e.type = r.type;
            return e;
        }
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Configuration

PM_TEST(rl_train_config_parsing_and_epsilon) {
    const KeyValues kv = parse_key_values("# c\n a = 1 \nb=x # trailing\n\n");
    CHECK_EQ(kv.size(), size_t{2});
    CHECK_EQ(kv.at("a"), std::string("1"));
    CHECK_EQ(kv.at("b"), std::string("x"));
    bool threw = false;
    try {
        train_config_from(parse_key_values("bogus=1\n"));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
        train_config_from(parse_key_values("steps=abc\n"));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    // The E1 template has the plan's values.
    const TrainConfig e1 =
        train_config_from(load_key_values(test::data_path("configs/e1_template.cfg")));
    CHECK_EQ(e1.map, std::string("loops_a"));
    CHECK_EQ(e1.opponent, std::string("P5"));
    CHECK_EQ(e1.k, 2);
    CHECK_EQ(e1.H, 100);
    CHECK_EQ(e1.gamma, 0.99);
    CHECK_EQ(e1.batch, 64);
    CHECK_EQ(e1.replay, int64_t{100000});
    CHECK_EQ(e1.warmup, int64_t{5000});
    CHECK_EQ(e1.update_every, int64_t{4});
    CHECK_EQ(e1.target_every, int64_t{100});
    CHECK_EQ(e1.nstep, 3);
    CHECK_EQ(e1.div_lo, -1.0);
    CHECK_EQ(e1.div_hi, 2.0);
    CHECK_EQ(e1.eps_steps, int64_t{100000});
    CHECK_EQ(e1.val_every, int64_t{25000});
    CHECK_EQ(e1.threads, 1);
    const TrainConfig g5 =
        train_config_from(load_key_values(test::data_path("configs/g5_sanity.cfg")));
    CHECK_EQ(g5.k, 1);
    CHECK_EQ(g5.opponent, std::string("P1"));
    CHECK_EQ(g5.steps, int64_t{200000});
    CHECK_EQ(g5.arm, std::string("vdn"));
    // The learning settings are the E1 ones (identical for every arm).
    CHECK_EQ(g5.target_every, e1.target_every);
    CHECK_EQ(g5.nstep, e1.nstep);
    CHECK_EQ(g5.div_lo, e1.div_lo);
    CHECK_EQ(g5.div_hi, e1.div_hi);
    CHECK_EQ(g5.lr, e1.lr);
    CHECK_EQ(g5.update_every, e1.update_every);
    // Built-in defaults match the template.
    const TrainConfig def;
    CHECK_EQ(def.target_every, e1.target_every);
    CHECK_EQ(def.nstep, e1.nstep);
    CHECK_EQ(def.div_lo, e1.div_lo);
    CHECK_EQ(def.div_hi, e1.div_hi);
    // nstep is parsed and validated (1..H).
    CHECK_EQ(train_config_from(parse_key_values("nstep=1\n")).nstep, 1);
    for (const char* bad : {"nstep=0\n", "nstep=101\n", "nstep=x\n"}) {
        threw = false;
        try {
            train_config_from(parse_key_values(bad));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }

    // Canonical text round trip.
    const TrainConfig back = train_config_from(parse_key_values(train_config_text(e1)));
    CHECK_EQ(train_config_text(back), train_config_text(e1));

    // Absolute epsilon schedule, counted after warm-up.
    CHECK_EQ(train_epsilon(e1, 0), 1.0);
    CHECK_EQ(train_epsilon(e1, 4999), 1.0);
    CHECK_EQ(train_epsilon(e1, 5000), 1.0);
    CHECK_NEAR(train_epsilon(e1, 55000), 0.525, 1e-12);
    CHECK_NEAR(train_epsilon(e1, 105000), 0.05, 1e-12);
    CHECK_NEAR(train_epsilon(e1, 300000), 0.05, 1e-12);
}

// ---------------------------------------------------------------------------------------------
// Evaluator

PM_TEST(rl_eval_heuristic_reproduces_baselines) {
    const Maze m = loops_a();
    const auto table = p5_table(m);
    const StartSet val = StartSet::load(test::data_path("maps/starts/loops_a_val.txt"), m);
    auto pac = make_pacman("P5", m, table);
    auto pac_ref = make_pacman("P5", m, table);
    struct Case {
        const char* rule;
        double eps;
        int expect_captures; // pm_baselines on the 500 validation starts (exact module report)
    };
    const Case cases[] = {{"G2", 0.0, 46}, {"G3", 0.4, 214}, {"G5", 0.2, -1}, {"G0", 0.0, -1}};
    for (const Case& c : cases) {
        auto pol = make_eval_policy(std::string("heuristic:") + c.rule, 2, 100);
        EvalOptions opt;
        opt.H = 100;
        opt.eps = c.eps;
        const EvalResult r = evaluate(m, *pac, *pol, val, opt);
        REQUIRE(r.episodes.size() == val.starts.size());
        char spec[32];
        std::snprintf(spec, sizeof spec, "%s:%.17g", c.rule, c.eps);
        auto team = make_ghost_team(spec);
        int mismatches = 0;
        for (size_t i = 0; i < val.starts.size(); i++) {
            const RefEpisode e =
                baselines_episode(m, *pac_ref, *team, val.starts[i], 0, val.ids[i], 100);
            const EpisodeRecord& g = r.episodes[i];
            mismatches += g.captured != e.captured || g.T != e.T || g.type != e.type ||
                          g.start_id != val.ids[i];
        }
        CHECK_EQ(mismatches, 0);
        if (c.expect_captures >= 0) CHECK_EQ(r.summary.captures, c.expect_captures);
        // A fixed eps in the spec overrides the evaluation eps.
        char fixed[48];
        std::snprintf(fixed, sizeof fixed, "heuristic:%s:%g", c.rule, c.eps);
        auto pol2 = make_eval_policy(fixed, 2, 100);
        EvalOptions opt2 = opt;
        opt2.eps = 0.77;
        opt2.limit = 50;
        const EvalResult r2 = evaluate(m, *pac, *pol2, val, opt2);
        CHECK_EQ(r2.episodes.size(), size_t{50});
        for (size_t i = 0; i < 50; i++)
            CHECK_EQ(r2.episodes[i].T, r.episodes[i].T);
    }
}

PM_TEST(rl_eval_cooperation_measures) {
    const Maze m = loops_a();
    auto cell = [&](int r, int c) {
        const int x = m.cell_of(r, c);
        REQUIRE(x >= 0);
        return x;
    };
    // Row 1, columns 1-9 is a straight corridor. Pac-Man (1,5) moves RIGHT to (1,6); ghost 0 at
    // (1,7) moves LEFT onto it (head-on, same cell); ghost 1 trails at (1,3).
    State s0;
    s0.k = 2;
    s0.pac = cell(1, 5);
    s0.ghost = {cell(1, 7), cell(1, 3), -1, -1};
    {
        const int ga[4] = {LEFT, RIGHT, 0, 0};
        const StepResult r = step(m, s0, RIGHT, ga, 100);
        REQUIRE(r.captured);
        const EpisodeMeasures em =
            episode_measures(m, {s0, r.next}, {RIGHT}, {{LEFT, RIGHT, 0, 0}}, true, r.type);
        CHECK(em.interception);
        CHECK(em.sandwich);
        CHECK_EQ(em.bunching, 0.0);
        CHECK(!em.cycle);
    }
    // Teammate ahead of Pac-Man at (1,9): no interception, no sandwich.
    {
        State s = s0;
        s.ghost[1] = cell(1, 9);
        const int ga[4] = {LEFT, LEFT, 0, 0};
        const StepResult r = step(m, s, RIGHT, ga, 100);
        REQUIRE(r.captured);
        const EpisodeMeasures em =
            episode_measures(m, {s, r.next}, {RIGHT}, {{LEFT, LEFT, 0, 0}}, true, r.type);
        CHECK(!em.interception);
        CHECK(!em.sandwich);
    }
    // Chasing from behind (ghost 0 follows Pac-Man moving the same way) is not head-on.
    {
        State s = s0;
        s.ghost = {cell(1, 4), cell(1, 2), -1, -1};
        const int ga[4] = {RIGHT, RIGHT, 0, 0};
        const StepResult r = step(m, s, STAY, ga, 100);
        REQUIRE(r.captured);
        const EpisodeMeasures em =
            episode_measures(m, {s, r.next}, {STAY}, {{RIGHT, RIGHT, 0, 0}}, true, r.type);
        CHECK(!em.interception);
    }
    // Timeout with a repeated configuration is a cycle; bunching counts post-step states.
    {
        State a = s0, b = s0;
        a.ghost = {cell(1, 1), cell(1, 1), -1, -1};
        b.ghost = {cell(1, 2), cell(1, 2), -1, -1};
        a.t = 0;
        b.t = 1;
        State a2 = a;
        a2.t = 2;
        State c = a2;
        c.ghost = {cell(1, 2), cell(2, 1), -1, -1};
        c.t = 3;
        const EpisodeMeasures em =
            episode_measures(m, {a, b, a2, c}, {STAY, STAY, STAY},
                             {{RIGHT, RIGHT, 0, 0}, {LEFT, LEFT, 0, 0}, {RIGHT, DOWN, 0, 0}}, false,
                             CaptureType::None);
        CHECK(em.cycle);
        CHECK_NEAR(em.bunching, 2.0 / 3.0, 1e-12);
        CHECK(!em.interception);
    }
    CHECK_EQ(start_parity(m, s0), std::string("00"));
    // Regression (review e3fix): the parity is the BFS-distance parity, identical to the plain
    // Manhattan parity on the bipartite bordered maps (E1 outputs unchanged), and '-' on a
    // non-bipartite borderless map, where the wrap-aware Manhattan parity can differ from the BFS
    // one (loops_a_wrap: Pac-Man (0,12), ghost (1,27): BFS 16, Manhattan 15).
    for (int a = 0; a < m.n(); a += 3)
        for (int b = 0; b < m.n(); b += 5) {
            State s{};
            s.k = 2;
            s.pac = a;
            s.ghost = {b, (a + b) % m.n(), -1, -1};
            std::string expect;
            for (int j = 0; j < 2; j++) {
                const int g = s.ghost[j];
                expect.push_back(static_cast<char>(
                    '0' + (std::abs(m.row(a) - m.row(g)) + std::abs(m.col(a) - m.col(g))) % 2));
            }
            CHECK_EQ(start_parity(m, s), expect);
        }
    {
        const Maze w = Maze::load(test::data_path("maps/test_borderless/loops_a_wrap.txt"));
        State s{};
        s.k = 2;
        s.pac = w.cell_of(0, 12);
        s.ghost = {w.cell_of(1, 27), w.cell_of(19, 14), -1, -1};
        REQUIRE(s.pac >= 0 && s.ghost[0] >= 0 && s.ghost[1] >= 0);
        CHECK_EQ(w.dist(s.pac, s.ghost[0]), 16);
        CHECK_EQ(start_parity(w, s), std::string("--"));
    }
}

PM_TEST(rl_eval_trace_replay_bit_exact) {
    const Maze m = loops_a();
    const auto table = p5_table(m);
    const StartSet val = StartSet::load(test::data_path("maps/starts/loops_a_val.txt"), m);
    auto pac = make_pacman("P5", m, table);
    const std::string dir = tmp_dir("traces");
    int captured_traces = 0, timeout_traces = 0, which = 0;
    for (const char* spec : {"heuristic:G3:0.4", "untrained:vdn:3", "untrained:shared:1"}) {
        auto pol = make_eval_policy(spec, 2, 100);
        EvalOptions opt;
        opt.H = 100;
        opt.eps = 0.3;
        opt.limit = 40;
        opt.p5_hash = table->hash();
        opt.run_id = "test";
        opt.trace_dir = dir + "/policy" + std::to_string(which++);
        const EvalResult r = evaluate(m, *pac, *pol, val, opt);
        for (const EpisodeRecord& e : r.episodes) {
            const std::string path =
                opt.trace_dir + "/trace_" + std::to_string(e.start_id) + ".txt";
            const std::string text = read_file(path);
            const Trace tr = read_trace(path, m);
            const ReplayResult rr = replay_trace(m, tr);
            CHECK(rr.ok);
            if (!rr.ok) std::fprintf(stderr, "  %s: %s\n", path.c_str(), rr.error.c_str());
            CHECK_EQ(trace_to_text(m, tr), text); // parse + serialise is the identity
            CHECK_EQ(tr.end_step, e.T);
            CHECK_EQ(tr.end == EndReason::Captured, e.captured);
            CHECK_EQ(tr.rng_key, stream_key("eval-ties", 0, static_cast<uint64_t>(e.start_id)));
            CHECK_EQ(tr.p5_hash, table->hash());
            // Learned policies record k*4 Q-values (+ Q_tot for VDN) per step.
            const bool learned = std::string(spec).rfind("untrained", 0) == 0;
            const size_t want_q =
                learned ? (std::string(spec).find("vdn") != std::string::npos ? 9u : 8u) : 0u;
            for (const TraceStep& ts : tr.steps)
                CHECK_EQ(ts.q.size(), want_q);
            // Re-running the episode reproduces the trace text bit for bit.
            Trace again;
            size_t idx = 0;
            while (val.ids[idx] != e.start_id)
                idx++;
            run_eval_episode(m, *pac, *pol, val.starts[idx], e.start_id, opt, &again);
            CHECK_EQ(trace_to_text(m, again), text);
            (e.captured ? captured_traces : timeout_traces)++;
        }
    }
    CHECK(captured_traces > 0);
    CHECK(timeout_traces > 0);
}

// ---------------------------------------------------------------------------------------------
// Trainer

PM_TEST(rl_train_smoke_each_arm) {
    const Maze m = loops_a();
    for (const char* arm : {"independent", "shared", "vdn"}) {
        const std::string out = tmp_dir(std::string("smoke_") + arm);
        const TrainConfig cfg = smoke_config(arm, out);
        const TrainResult r = train(cfg, kRoot, false);
        CHECK_EQ(r.status, std::string("OK"));
        CHECK_EQ(r.joint_steps, int64_t{3000});
        CHECK_EQ(r.updates, int64_t{(3000 - 500) / 4});
        CHECK(!fs::exists(out + "/FAILED_divergence"));
        const auto log = lines_of(out + "/train_log.csv");
        CHECK_EQ(log.size(), size_t{1 + 3000 / 250});
        CHECK(log.size() > 1 && log[0].rfind("joint_step,episodes,updates", 0) == 0);
        const auto val = lines_of(out + "/val.csv");
        CHECK_EQ(val.size(), size_t{4});
        REQUIRE(r.val.size() == 3);
        for (int64_t s : {1000, 2000, 3000})
            CHECK(fs::exists(out + "/snap_" + std::to_string(s) + ".pt"));
        const std::string run = read_file(out + "/run.txt");
        CHECK(run.find("status=OK") != std::string::npos);
        CHECK(run.find("p5_table_hash=") != std::string::npos);
        CHECK(run.find("git_commit=") != std::string::npos);
        CHECK(run.find("val_file_sha256=1bcef280") != std::string::npos);

        // Evaluating the last snapshot with the evaluator gives the trainer's validation result.
        const auto table = p5_table(m);
        auto pac = make_pacman("P5", m, table);
        const StartSet vs = StartSet::load(test::data_path("maps/starts/loops_a_val.txt"), m);
        auto pol = make_eval_policy("snapshot:" + out + "/snap_3000.pt", 2, 100);
        EvalOptions opt;
        opt.limit = cfg.val_limit;
        const EvalResult er = evaluate(m, *pac, *pol, vs, opt);
        CHECK_EQ(er.summary.capture_rate, r.val.back().capture_rate);
        CHECK_EQ(er.summary.rmst, r.val.back().rmst);
        // A snapshot refuses a different horizon.
        bool threw = false;
        try {
            make_eval_policy("snapshot:" + out + "/snap_3000.pt", 2, 50);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    }
}

PM_TEST(rl_train_determinism_and_prefix) {
    const std::string a = tmp_dir("det_a"), b = tmp_dir("det_b"), c = tmp_dir("det_c");
    TrainConfig ca = smoke_config("shared", a);
    TrainConfig cb = smoke_config("shared", b);
    const TrainResult ra = train(ca, kRoot, false);
    const TrainResult rb = train(cb, kRoot, false);
    CHECK_EQ(ra.status, std::string("OK"));
    CHECK_EQ(read_file(a + "/train_log.csv"), read_file(b + "/train_log.csv"));
    CHECK_EQ(read_file(a + "/val.csv"), read_file(b + "/val.csv"));
    // A shorter run with the same seed is an exact prefix (absolute epsilon schedule, separate
    // streams for validation).
    TrainConfig cc = smoke_config("shared", c);
    cc.steps = 1500;
    train(cc, kRoot, false);
    const auto la = lines_of(a + "/train_log.csv"), lc = lines_of(c + "/train_log.csv");
    REQUIRE(lc.size() == 7);
    for (size_t i = 0; i < lc.size(); i++)
        CHECK_EQ(lc[i], la[i]);
    // A different seed gives a different log.
    TrainConfig cd = smoke_config("shared", tmp_dir("det_d"));
    cd.seed = 1;
    cd.steps = 1500;
    train(cd, kRoot, false);
    CHECK(read_file(cd.out_dir + "/train_log.csv") != read_file(c + "/train_log.csv"));
}

PM_TEST(rl_train_divergence_stops_run) {
    const std::string out = tmp_dir("diverge");
    TrainConfig cfg = smoke_config("shared", out);
    cfg.warmup = 100;
    cfg.div_lo = 0.9;     // every freshly initialised network fits values below 0.9
    cfg.div_patience = 1; // stop at the first out-of-range update (the one-update rule)
    const TrainResult r = train(cfg, kRoot, false);
    CHECK_EQ(r.status, std::string("FAILED_divergence"));
    CHECK(fs::exists(out + "/FAILED_divergence"));
    CHECK_EQ(r.updates, int64_t{1});
    CHECK_EQ(r.joint_steps, int64_t{104});
    CHECK(read_file(out + "/run.txt").find("status=FAILED_divergence") != std::string::npos);
    CHECK_EQ(lines_of(out + "/train_log.csv").size(), size_t{2});
}

// Regression (G5 seed 0, plan bounds [-0.1, 1.1]): a fitted max of 1.1056 in the 82k-83k window
// stopped a run that was still learning; healthy runs overshoot to 1.2-1.7 and undershoot to
// -0.6. With the [-1, 2] bounds such transients pass; real blow-ups and non-finite losses still
// stop the run.
PM_TEST(rl_train_divergence_patience_stops_after_streak) {
    const std::string out = tmp_dir("diverge_patience");
    TrainConfig cfg = smoke_config("shared", out);
    cfg.warmup = 100;
    cfg.div_lo = 0.9;     // out of range from the first update on
    cfg.div_patience = 5; // ... so the run stops after exactly 5 consecutive updates
    const TrainResult r = train(cfg, kRoot, false);
    CHECK_EQ(r.status, std::string("FAILED_divergence"));
    CHECK_EQ(r.updates, int64_t{5});
}

PM_TEST(rl_train_divergence_bounds) {
    const TrainConfig c =
        train_config_from(load_key_values(test::data_path("configs/g5_sanity.cfg")));
    auto stats = [](double loss, double lo, double hi) {
        UpdateStats st;
        st.loss = loss;
        st.fitted_min = lo;
        st.fitted_max = hi;
        st.fitted_mean = 0.5 * (lo + hi);
        return st;
    };
    CHECK(!diverged(stats(0.01, 0.0, 1.1056), c)); // the G5 seed-0 stop
    CHECK(!diverged(stats(0.01, -0.6, 1.72), c));  // largest healthy excursions measured
    CHECK(!diverged(stats(0.01, -1.0, 2.0), c));   // bounds are inclusive
    CHECK(diverged(stats(0.01, 0.0, 2.01), c));
    CHECK(diverged(stats(0.01, -1.01, 1.0), c));
    CHECK(diverged(stats(0.01, 0.0, 2.66), c)); // lr 1e-3 / target 500 blow-up of the study
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(diverged(stats(nan, 0.0, 1.0), c));
    CHECK(diverged(stats(inf, 0.0, 1.0), c));
    CHECK(diverged(stats(0.01, nan, 1.0), c));
    CHECK(diverged(stats(0.01, 0.0, nan), c));
    // The plan's original bounds would have stopped the G5 run.
    TrainConfig plan = c;
    plan.div_lo = -0.1;
    plan.div_hi = 1.1;
    CHECK(diverged(stats(0.01, 0.0, 1.1056), plan));
}

PM_TEST(rl_train_divergence_patience) {
    TrainConfig c = train_config_from(load_key_values(test::data_path("configs/e1_template.cfg")));
    CHECK_EQ(c.div_patience, int64_t{1000});
    CHECK_NEAR(c.div_hard, 10.0, 0.0);
    auto stats = [](double loss, double lo, double hi) {
        UpdateStats st;
        st.loss = loss;
        st.fitted_min = lo;
        st.fitted_max = hi;
        st.fitted_mean = 0.5 * (lo + hi);
        return st;
    };
    // The G4 pilot VDN seed-0 stop: one batch at Q_tot -1.0047 with loss 0.0012 is not divergence.
    int64_t streak = 0;
    CHECK(!divergence_stop(stats(0.0012, -1.00468886, 1.0126), c, streak));
    CHECK_EQ(streak, int64_t{1});
    CHECK(!divergence_stop(stats(0.001, -0.3, 1.0), c, streak)); // back inside: streak resets
    CHECK_EQ(streak, int64_t{0});
    // A sustained excursion stops exactly at the patience.
    for (int64_t i = 1; i < c.div_patience; i++)
        CHECK(!divergence_stop(stats(0.01, 0.0, 2.5), c, streak));
    CHECK(divergence_stop(stats(0.01, 0.0, 2.5), c, streak));
    // Hard bound and non-finite values stop at once.
    streak = 0;
    CHECK(divergence_stop(stats(0.01, 0.0, 10.5), c, streak));
    CHECK(divergence_stop(stats(0.01, -10.5, 0.0), c, streak));
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(divergence_stop(stats(nan, 0.0, 1.0), c, streak));
    CHECK(divergence_stop(stats(0.01, nan, 1.0), c, streak));
    // patience 1 reproduces the one-update rule of diverged().
    c.div_patience = 1;
    streak = 0;
    CHECK(divergence_stop(stats(0.01, 0.0, 2.01), c, streak) ==
          diverged(stats(0.01, 0.0, 2.01), c));
    streak = 0;
    CHECK(divergence_stop(stats(0.01, 0.0, 1.5), c, streak) == diverged(stats(0.01, 0.0, 1.5), c));
}

PM_TEST(rl_train_start_exclusion) {
    const Maze m = loops_a();
    const uint64_t seed = 7;
    // The first protocol-R draw of episode 3 and the draw after it.
    Stream st(stream_key("train-starts", seed, 3));
    const State first = sample_start(m, 2, st);
    const State second = sample_start(m, 2, st);
    StartExclusion none;
    CHECK(draw_training_start(m, 2, seed, 3, none) == first);

    // Exclude the slot-swapped twin of the first draw: it is redrawn.
    StartSet set;
    set.map_name = m.name();
    set.map_sha256 = m.file_sha256();
    set.k = 2;
    set.purpose = "test";
    State twin = first;
    std::swap(twin.ghost[0], twin.ghost[1]);
    set.ids = {0};
    set.starts = {twin};
    const std::string path = tmp_dir("exclusion") + "/ex.txt";
    set.save(path, m);
    StartExclusion ex;
    ex.add(StartSet::load(path, m));
    CHECK_EQ(ex.size(), first.ghost[0] == first.ghost[1] ? size_t{1} : size_t{2});
    CHECK(ex.contains(first));
    CHECK(ex.contains(twin));
    CHECK(!ex.contains(second));
    CHECK(draw_training_start(m, 2, seed, 3, ex) == second);

    // The real validation + test exclusion holds 2 x 1000 tuples minus coinciding-ghost twins.
    StartExclusion vt;
    vt.add(StartSet::load(test::data_path("maps/starts/loops_a_val.txt"), m));
    vt.add(StartSet::load(test::data_path("maps/starts/loops_a_test.txt"), m));
    CHECK(vt.size() > 1900 && vt.size() <= 2000);
    for (uint64_t e = 0; e < 3000; e++)
        CHECK(!vt.contains(draw_training_start(m, 2, 0, e, vt)));
}

PM_TEST(rl_train_learner_fits_capture_transitions) {
    // Learning check independent of exploration: a replay filled from epsilon-perturbed G2-chaser
    // episodes (k = 1 vs P1, so about 3.5% of entries are captures). Training must raise the
    // fitted value of the capture transitions (target 1) well above the untrained value.
    // Measured (deterministic): 0.124 -> 0.281 after 2000 updates; 0.10 -> 0.64 after 4000
    // updates on 30000 entries. Learning from rare captures is slow, not absent.
    const Maze m = loops_a();
    const int H = 100;
    Replay rp(100000, 1);
    auto pac = make_scripted_pacman("P1");
    auto team = make_ghost_team("G2:0.2");
    for (uint64_t e = 0; rp.size() < 15000; e++) {
        Stream st(stream_key("test-chaser", 0, e));
        State s = sample_start(m, 1, st);
        while (true) {
            const int pa = pac->act(m, s, st);
            int ga[4] = {0, 0, 0, 0};
            team->act(m, s, st, ga);
            const StepResult r = step(m, s, pa, ga, H);
            rp.push(s, ga, r.reward, r.next, r.done, r.type);
            if (r.done) break;
            s = r.next;
        }
    }
    REQUIRE(rp.captures() > 300);
    LearnerConfig lc;
    lc.arm = Arm::Shared;
    lc.k = 1;
    lc.H = H;
    lc.lr = 3e-4;
    Learner l(lc);
    auto mean_q_capture = [&]() {
        double sum = 0;
        int n = 0;
        for (int64_t i = 0; i < rp.size(); i++) {
            if (!rp.done(i) || rp.reward(i) != 1.0) continue;
            sum += l.q_values(m, rp.state(i))[0][rp.at(i).act[0]];
            n++;
        }
        return sum / n;
    };
    const double before = mean_q_capture();
    for (int u = 0; u < 2000; u++) {
        Stream rs(stream_key("replay-sample", 0, static_cast<uint64_t>(u)));
        l.update(m, rp, rp.sample(64, rs));
        if ((u + 1) % 500 == 0) l.sync_target();
    }
    const double after = mean_q_capture();
    std::fprintf(stderr, "  mean Q on %lld capture transitions: %.3f -> %.3f\n",
                 static_cast<long long>(rp.captures()), before, after);
    CHECK(after > before + 0.1);
    CHECK(after < 1.1);
}

// An out_dir holding another run's outputs is refused; with overwrite those outputs are removed
// first, so no stale snapshot sits next to the new run's files. run.txt carries the provenance.
PM_TEST(rl_train_out_dir_reuse) {
    const std::string out = tmp_dir("reuse");
    std::ofstream(out + "/notes.txt") << "not a run output\n";
    TrainConfig c1 = smoke_config("vdn", out);
    c1.steps = 600;
    c1.warmup = 500;
    c1.val_every = 300;
    c1.val_limit = 5;
    c1.log_every = 300;
    CHECK_EQ(train(c1, kRoot, false).status, std::string("OK")); // unrelated files are fine
    CHECK(fs::exists(out + "/snap_600.pt"));
    const std::string run1 = read_file(out + "/run.txt");
    for (const char* key : {"git_commit=", "source_digest=", "build_git_commit=",
                            "build_source_digest=", "build_matches_source="})
        CHECK(run1.find(std::string("\n") + key) != std::string::npos);
    CHECK_EQ(run_outputs_in(out), (std::vector<std::string>{"run.txt", "snap_300.pt", "snap_600.pt",
                                                            "train_log.csv", "val.csv"}));

    TrainConfig c2 = c1;
    c2.arm = "shared";
    c2.steps = 300;
    bool threw = false;
    try {
        train(c2, kRoot, false);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    CHECK_EQ(read_file(out + "/run.txt"), run1); // nothing touched

    CHECK_EQ(train(c2, kRoot, false, true).status, std::string("OK"));
    CHECK(fs::exists(out + "/snap_300.pt"));
    CHECK(!fs::exists(out + "/snap_600.pt"));
    CHECK(fs::exists(out + "/notes.txt"));
    CHECK_EQ(read_snapshot_meta(out + "/snap_300.pt").arm, std::string("shared"));
    CHECK(read_file(out + "/run.txt").find("arm=shared") != std::string::npos);
}

// untrained:<arm> (ARCHITECTURE.md) is untrained:<arm>:0; malformed seeds are rejected.
PM_TEST(rl_eval_untrained_spec_default_seed) {
    const Maze m = loops_a();
    const auto table = p5_table(m);
    const StartSet val = StartSet::load(test::data_path("maps/starts/loops_a_val.txt"), m);
    auto pac = make_pacman("P3", m, table);
    // The traces record every Q-value, so equal traces mean equal networks.
    const std::string dir = tmp_dir("untrained_spec");
    auto trace_text = [&](const char* spec, const std::string& sub) {
        auto pol = make_eval_policy(spec, 2, 100);
        EvalOptions opt;
        opt.limit = 3;
        opt.eps = 0.1;
        opt.p5_hash = table->hash();
        opt.trace_dir = dir + "/" + sub;
        const EvalResult r = evaluate(m, *pac, *pol, val, opt);
        std::string all;
        for (const EpisodeRecord& e : r.episodes)
            all += read_file(opt.trace_dir + "/trace_" + std::to_string(e.start_id) + ".txt");
        return all;
    };
    const std::string a = trace_text("untrained:vdn", "a");
    const std::string b = trace_text("untrained:vdn:0", "b");
    const std::string c = trace_text("untrained:vdn:1", "c");
    CHECK(!a.empty());
    CHECK_EQ(a, b);
    CHECK(a != c);
    for (const char* bad : {"untrained:vdn:x", "untrained:vdn:1:2", "untrained:nope"}) {
        bool threw = false;
        try {
            make_eval_policy(bad, 2, 100);
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
}
