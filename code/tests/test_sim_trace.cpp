// Trace write/read/replay and start-set save/load.
#include "harness.hpp"

#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/sha256.hpp"
#include "sim/startset.hpp"
#include "sim/trace.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unistd.h>

using namespace pm;

namespace {

std::string temp_path(const std::string& tag) {
    return (std::filesystem::temp_directory_path() /
            ("pm_test_" + tag + "_" + std::to_string(::getpid()) + ".txt"))
        .string();
}

Trace record(const Maze& m, GhostTeamPolicy& team, PacmanPolicy& pac, int start_id, int H) {
    Trace tr;
    tr.run_id = "unit test run";
    tr.policy = team.name();
    tr.checkpoint = "none";
    tr.map = m.name();
    tr.map_sha256 = m.file_sha256();
    tr.k = 2;
    tr.H = H;
    tr.start_id = start_id;
    tr.eval_eps = 0.1;
    tr.rng_key = stream_key("eval-ties", 3, start_id);
    Stream starts(stream_key("train-starts", 3, start_id));
    Stream rng(tr.rng_key);
    Stream qrng(stream_key("test-q", 3, start_id));
    State s = sample_start(m, 2, starts);
    tr.start = s;
    while (true) {
        TraceStep st;
        st.s = s;
        st.a_pac = pac.act(m, s, rng);
        team.act(m, s, rng, st.a_ghost.data());
        for (int j = 0; j < 2; j++)
            st.mask_ghost[j] = ghost_legal(m, s.ghost[j]);
        // Awkward floats to exercise exact round-tripping.
        for (int i = 0; i < 9; i++)
            st.q.push_back(static_cast<float>((qrng.uniform01() - 0.3) * std::pow(10.0, i - 6)));
        st.shaping = qrng.uniform01() * 1e-3 - 0.0001;
        const StepResult r = step(m, s, st.a_pac, st.a_ghost.data(), H);
        st.reward = r.reward;
        tr.steps.push_back(st);
        s = r.next;
        if (r.done) {
            tr.end = r.captured ? EndReason::Captured : EndReason::Timeout;
            tr.end_step = r.next.t;
            tr.end_type = r.type;
            break;
        }
    }
    return tr;
}

bool equal_traces(const Trace& a, const Trace& b) {
    if (a.format != b.format || a.run_id != b.run_id || a.policy != b.policy ||
        a.checkpoint != b.checkpoint || a.map != b.map || a.map_sha256 != b.map_sha256 ||
        a.p5_hash != b.p5_hash || a.k != b.k || a.H != b.H || a.start_id != b.start_id ||
        !(a.start == b.start) || a.eval_eps != b.eval_eps || a.rng_key != b.rng_key ||
        a.end != b.end || a.end_step != b.end_step || a.end_type != b.end_type ||
        a.steps.size() != b.steps.size())
        return false;
    for (size_t i = 0; i < a.steps.size(); i++) {
        const auto &x = a.steps[i], &y = b.steps[i];
        if (!(x.s == y.s) || x.a_pac != y.a_pac || x.q != y.q || x.reward != y.reward ||
            x.shaping != y.shaping)
            return false;
        for (int j = 0; j < a.k; j++)
            if (x.a_ghost[j] != y.a_ghost[j] || x.mask_ghost[j] != y.mask_ghost[j]) return false;
    }
    return true;
}

} // namespace

PM_TEST(trace_write_read_replay_bit_exact) {
    const Maze m = Maze::load(test::data_path("maps/loops_a.txt"));
    int captured = 0, timeouts = 0, swaps = 0;
    for (const char* spec : {"G5:0.2", "G2", "G0"}) {
        auto team = make_ghost_team(spec);
        P3FleeBfs pac;
        for (int id = 0; id < 25; id++) {
            const Trace tr = record(m, *team, pac, id, 100);
            const std::string path = temp_path("trace");
            write_trace(path, m, tr);
            const Trace back = read_trace(path, m);
            std::remove(path.c_str());
            CHECK(equal_traces(tr, back));
            CHECK_EQ(trace_to_text(m, back), trace_to_text(m, tr));
            const ReplayResult rr = replay_trace(m, back);
            if (!rr.ok) std::fprintf(stderr, "  replay error: %s\n", rr.error.c_str());
            CHECK(rr.ok);
            captured += tr.end == EndReason::Captured;
            timeouts += tr.end == EndReason::Timeout;
            swaps += tr.end_type == CaptureType::Swap;
        }
    }
    CHECK(captured > 0);
    CHECK(timeouts > 0);
    std::fprintf(stderr, "  traces: %d captured (%d swap), %d timeouts\n", captured, swaps,
                 timeouts);
}

PM_TEST(trace_replay_detects_tampering) {
    const Maze m = Maze::load(test::data_path("maps/loops_a.txt"));
    auto team = make_ghost_team("G5:0.2");
    P3FleeBfs pac;
    Trace tr = record(m, *team, pac, 1, 100);
    REQUIRE(tr.steps.size() > 3);
    REQUIRE(replay_trace(m, tr).ok);
    {
        Trace t = tr;
        // Change a ghost action to another legal one.
        auto& st = t.steps[1];
        for (int d = 0; d < 4; d++)
            if ((st.mask_ghost[0] >> d & 1) && d != st.a_ghost[0]) {
                st.a_ghost[0] = d;
                break;
            }
        CHECK(!replay_trace(m, t).ok);
    }
    {
        Trace t = tr;
        t.steps[0].reward = 0.5;
        CHECK(!replay_trace(m, t).ok);
    }
    {
        Trace t = tr;
        t.end_step += 1;
        CHECK(!replay_trace(m, t).ok);
    }
    {
        Trace t = tr;
        t.end = t.end == EndReason::Captured ? EndReason::Timeout : EndReason::Captured;
        CHECK(!replay_trace(m, t).ok);
    }
    {
        Trace t = tr;
        t.steps[2].mask_ghost[1] ^= 1;
        CHECK(!replay_trace(m, t).ok);
    }
    {
        Trace t = tr;
        t.steps.pop_back();
        CHECK(!replay_trace(m, t).ok);
    }
    {
        Trace t = tr;
        t.map_sha256 = std::string(64, '0');
        CHECK(!replay_trace(m, t).ok);
    }
}

PM_TEST(trace_text_format) {
    const Maze m = Maze::load(test::data_path("maps/loops_a.txt"));
    auto team = make_ghost_team("G3");
    P3FleeBfs pac;
    Trace tr = record(m, *team, pac, 4, 100);
    tr.steps.front().q.clear(); // an empty q field is allowed
    const std::string text = trace_to_text(m, tr);
    CHECK(text.rfind("# format 1\n# run_id unit test run\n", 0) == 0);
    CHECK(text.find("\n# end reason ") != std::string::npos);
    const Trace back = trace_from_text(text, m);
    CHECK(equal_traces(tr, back));
    CHECK(replay_trace(m, back).ok);
}

PM_TEST(startset_save_load_roundtrip) {
    const Maze m = Maze::load(test::data_path("maps/vendored.txt"));
    StartSet s;
    s.map_name = m.name();
    s.map_sha256 = m.file_sha256();
    s.k = 3;
    s.purpose = "unit test set";
    Stream rng(stream_key("test-startset", 0, 0));
    for (int i = 0; i < 50; i++) {
        s.ids.push_back(i);
        s.starts.push_back(sample_start(m, 3, rng));
    }
    const std::string path = temp_path("startset");
    const std::string h = s.save(path, m);
    CHECK_EQ(h, sha256_file(path));
    const StartSet back = StartSet::load(path, m);
    CHECK_EQ(back.file_sha256, h);
    CHECK_EQ(back.k, 3);
    CHECK_EQ(back.purpose, s.purpose);
    CHECK_EQ(back.map_name, std::string("vendored"));
    CHECK(back.ids == s.ids);
    CHECK(back.starts == s.starts);
    CHECK_EQ(back.to_text(m), s.to_text(m));
    // A different map is rejected.
    const Maze other = Maze::load(test::data_path("maps/loops_a.txt"));
    bool threw = false;
    try {
        StartSet::load(path, other);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    std::remove(path.c_str());
}

PM_TEST(startset_checks_ghost_count_before_rows) {
    const Maze m = Maze::load(test::data_path("maps/loops_a.txt"));
    const std::string path = temp_path("startset_count");
    auto load = [&](const std::string& body) {
        std::ofstream out(path);
        out << "# map " << m.name() << " sha256 " << m.file_sha256() << '\n' << body;
        out.close();
        REQUIRE(out.good());
        return StartSet::load(path, m);
    };
    auto rejects_at = [&](const std::string& body, int line) {
        try {
            load(body);
        } catch (const std::runtime_error& e) {
            return std::string(e.what()).starts_with(path + ":" + std::to_string(line) + ":");
        }
        return false;
    };
    CHECK(rejects_at("# k 0\n0 1 1\n", 2));
    CHECK(rejects_at("# k 5\n0 1 1 1 9 1 9 1 9 1 9 1 9\n", 2));
    CHECK(rejects_at("# k 1x\n0 1 1 1 9\n", 2));
    CHECK(rejects_at("# k 1\n# k 1\n0 1 1 1 9\n", 3));
    CHECK(rejects_at("# k 1\n0 1 1 1 9\n# k 2\n", 4));
    StartSet s = load("# k 4\n0 1 1 1 9 1 9 1 9 1 9\n");
    std::remove(path.c_str());
    REQUIRE(s.starts.size() == 1);
    CHECK_EQ(s.starts.front().k, kMaxGhosts);
    CHECK_EQ(s.starts.front().ghost.back(), m.cell_of(1, 9));
    s.k = s.starts.front().k = kMaxGhosts + 1;
    bool threw = false;
    try {
        s.to_text(m);
    } catch (const std::logic_error&) {
        threw = true;
    }
    CHECK(threw);
}

PM_TEST(trace_swap_capture_roundtrip) {
    // Hand-built episode on loops_a's top corridor ending in a swap capture.
    const Maze m = Maze::load(test::data_path("maps/loops_a.txt"));
    Trace tr;
    tr.map = m.name();
    tr.map_sha256 = m.file_sha256();
    tr.k = 2;
    tr.H = 100;
    tr.start_id = 0;
    State s;
    s.k = 2;
    s.t = 0;
    s.pac = m.cell_of(1, 3);
    s.ghost[0] = m.cell_of(1, 6);
    s.ghost[1] = m.cell_of(1, 1);
    tr.start = s;
    const int pac_moves[2] = {RIGHT, RIGHT};
    const int ghost_moves[2][2] = {{LEFT, RIGHT}, {LEFT, RIGHT}};
    for (int i = 0; i < 2; i++) {
        TraceStep st;
        st.s = s;
        st.a_pac = pac_moves[i];
        st.a_ghost[0] = ghost_moves[i][0];
        st.a_ghost[1] = ghost_moves[i][1];
        for (int j = 0; j < 2; j++)
            st.mask_ghost[j] = ghost_legal(m, s.ghost[j]);
        const StepResult r = step(m, s, st.a_pac, st.a_ghost.data(), tr.H);
        st.reward = r.reward;
        tr.steps.push_back(st);
        s = r.next;
        if (r.done) {
            CHECK(r.type == CaptureType::Swap);
            tr.end = EndReason::Captured;
            tr.end_step = r.next.t;
            tr.end_type = r.type;
        }
    }
    REQUIRE(tr.end == EndReason::Captured);
    const Trace back = trace_from_text(trace_to_text(m, tr), m);
    CHECK(equal_traces(tr, back));
    CHECK(back.end_type == CaptureType::Swap);
    CHECK(replay_trace(m, back).ok);
    Trace t = back;
    t.end_type = CaptureType::SameCell;
    CHECK(!replay_trace(m, t).ok);
}
