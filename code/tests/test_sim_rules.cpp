// Capture rules, call-order irrelevance, determinism and protocol-R starts.
#include "harness.hpp"

#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

using namespace pm;

namespace {

Maze loops_a() {
    return Maze::load(test::data_path("maps/loops_a.txt"));
}

State make(const Maze& m, std::pair<int, int> p, std::vector<std::pair<int, int>> g, int t = 0) {
    State s;
    s.pac = m.cell_of(p.first, p.second);
    s.k = static_cast<int>(g.size());
    s.t = t;
    for (int j = 0; j < s.k; j++)
        s.ghost[j] = m.cell_of(g[j].first, g[j].second);
    REQUIRE(s.pac >= 0);
    for (int j = 0; j < s.k; j++)
        REQUIRE(s.ghost[j] >= 0);
    return s;
}

} // namespace

// loops_a row 1 is a horizontal corridor from (1,1) to (1,9).
PM_TEST(capture_same_cell) {
    const Maze m = loops_a();
    // Both move onto (1,4).
    State s = make(m, {1, 3}, {{1, 5}});
    int a[1] = {LEFT};
    StepResult r = step(m, s, RIGHT, a, 100);
    CHECK(r.captured);
    CHECK(r.type == CaptureType::SameCell);
    CHECK(r.done);
    CHECK(!r.timeout);
    CHECK_EQ(r.reward, 1.0);
    CHECK_EQ(r.next.t, 1);
    CHECK_EQ(r.next.pac, m.cell_of(1, 4));
    CHECK_EQ(r.next.ghost[0], m.cell_of(1, 4));
}

PM_TEST(capture_swap) {
    const Maze m = loops_a();
    State s = make(m, {1, 3}, {{1, 4}});
    int a[1] = {LEFT};
    StepResult r = step(m, s, RIGHT, a, 100);
    CHECK(r.captured);
    CHECK(r.type == CaptureType::Swap);
    CHECK_EQ(r.reward, 1.0);
    CHECK_EQ(r.next.pac, m.cell_of(1, 4));
    CHECK_EQ(r.next.ghost[0], m.cell_of(1, 3));
}

PM_TEST(follow_is_not_capture) {
    const Maze m = loops_a();
    // Ghost directly behind Pac-Man, both move the same way.
    State s = make(m, {1, 3}, {{1, 4}});
    int a[1] = {LEFT};
    StepResult r = step(m, s, LEFT, a, 100);
    CHECK(!r.captured);
    CHECK(r.type == CaptureType::None);
    CHECK_EQ(r.reward, 0.0);
    CHECK(!r.done);
    // Pac-Man moves into the cell the ghost is leaving (the ghost moves away): no capture.
    s = make(m, {1, 3}, {{1, 4}});
    a[0] = RIGHT;
    r = step(m, s, RIGHT, a, 100);
    CHECK(!r.captured);
    CHECK_EQ(r.next.pac, m.cell_of(1, 4));
    CHECK_EQ(r.next.ghost[0], m.cell_of(1, 5));
}

PM_TEST(pacman_stay_with_ghost_moving_in) {
    const Maze m = loops_a();
    State s = make(m, {1, 3}, {{1, 4}});
    int a[1] = {LEFT};
    StepResult r = step(m, s, STAY, a, 100);
    CHECK(r.captured);
    CHECK(r.type == CaptureType::SameCell);
    // Staying while the ghost moves away: no capture.
    a[0] = RIGHT;
    r = step(m, s, STAY, a, 100);
    CHECK(!r.captured);
    CHECK_EQ(r.next.pac, s.pac);
}

PM_TEST(same_cell_takes_precedence_and_ghosts_share_cells) {
    const Maze m = loops_a();
    // Ghost 0 swaps with Pac-Man, ghost 1 lands on Pac-Man's new cell.
    State s = make(m, {1, 3}, {{1, 4}, {1, 5}});
    int a[2] = {LEFT, LEFT};
    StepResult r = step(m, s, RIGHT, a, 100);
    CHECK(r.captured);
    CHECK(r.type == CaptureType::SameCell);
    // Ghosts may occupy and pass through the same cell.
    s = make(m, {1, 1}, {{1, 6}, {1, 8}});
    int b[2] = {RIGHT, LEFT};
    r = step(m, s, STAY, b, 100);
    CHECK(!r.captured);
    CHECK_EQ(r.next.ghost[0], r.next.ghost[1]);
    s = r.next;
    int c[2] = {RIGHT, LEFT}; // pass through each other
    r = step(m, s, STAY, c, 100);
    CHECK(!r.captured);
    CHECK_EQ(r.next.ghost[0], m.cell_of(1, 8));
    CHECK_EQ(r.next.ghost[1], m.cell_of(1, 6));
}

PM_TEST(timeout_and_capture_at_horizon) {
    const Maze m = loops_a();
    State s = make(m, {1, 1}, {{1, 8}}, 99);
    int a[1] = {LEFT};
    StepResult r = step(m, s, STAY, a, 100);
    CHECK(r.timeout);
    CHECK(r.done);
    CHECK(!r.captured);
    CHECK_EQ(r.next.t, 100);
    // Capture wins a tie with the horizon.
    s = make(m, {1, 3}, {{1, 4}}, 99);
    r = step(m, s, STAY, a, 100);
    CHECK(r.captured);
    CHECK(!r.timeout);
    CHECK(r.done);
}

PM_TEST(illegal_actions_throw) {
    const Maze m = loops_a();
    State s = make(m, {1, 3}, {{1, 6}});
    int up[1] = {UP}, left[1] = {LEFT}, stay[1] = {STAY};
    auto throws = [&](int pa, int* ga) {
        try {
            step(m, s, pa, ga, 100);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(throws(UP, left));    // wall above (1,3)
    CHECK(throws(LEFT, up));    // wall above (1,6)
    CHECK(throws(LEFT, stay));  // ghosts cannot stay
    CHECK(throws(7, left));     // out of range
    CHECK(!throws(LEFT, left)); // legal
}

PM_TEST(ghost_slot_permutation_is_equivariant) {
    // Permuting ghost slots (with their actions) permutes the result and leaves capture unchanged.
    const Maze m = loops_a();
    Stream rng(stream_key("test-perm", 0, 0));
    for (int it = 0; it < 20000; it++) {
        State s;
        s.k = 1 + it % 4;
        s.t = 0;
        s.pac = static_cast<int>(rng.uniform(m.n()));
        for (int j = 0; j < s.k; j++) {
            // Bias towards nearby ghosts so captures occur.
            int c = s.pac;
            const int walk = static_cast<int>(rng.uniform(4));
            for (int w = 0; w < walk; w++) {
                const uint8_t mask = ghost_legal(m, c);
                int d;
                do
                    d = static_cast<int>(rng.uniform(4));
                while (!(mask >> d & 1));
                c = m.neighbor(c, d);
            }
            s.ghost[j] = c;
        }
        int pa;
        do
            pa = static_cast<int>(rng.uniform(5));
        while (!(pac_legal(m, s.pac) >> pa & 1));
        int ga[4];
        for (int j = 0; j < s.k; j++) {
            do
                ga[j] = static_cast<int>(rng.uniform(4));
            while (!(ghost_legal(m, s.ghost[j]) >> ga[j] & 1));
        }
        const StepResult r = step(m, s, pa, ga, 100);
        int perm[4] = {0, 1, 2, 3};
        std::reverse(perm, perm + s.k);
        State sp = s;
        int gp[4];
        for (int j = 0; j < s.k; j++) {
            sp.ghost[j] = s.ghost[perm[j]];
            gp[j] = ga[perm[j]];
        }
        const StepResult rp = step(m, sp, pa, gp, 100);
        CHECK_EQ(r.captured, rp.captured);
        CHECK(r.type == rp.type);
        CHECK_EQ(r.next.pac, rp.next.pac);
        for (int j = 0; j < s.k; j++)
            CHECK_EQ(rp.next.ghost[j], r.next.ghost[perm[j]]);
    }
}

namespace {

struct Episode {
    std::vector<State> states;
    std::vector<int> pac_actions;
    std::vector<std::array<int, 4>> ghost_actions;
    bool captured = false;
};

// Runs one episode. Each controller has its own stream; pac_first selects the call order.
Episode run_episode(const Maze& m, PacmanPolicy& pac, GhostTeamPolicy& team, uint64_t seed,
                    int start_id, int k, int H, bool pac_first) {
    Stream starts(stream_key("train-starts", seed, start_id));
    Stream pac_rng(stream_key("eval-ties", seed, start_id));
    Stream ghost_rng(stream_key("explore", seed, start_id));
    Episode e;
    State s = sample_start(m, k, starts);
    e.states.push_back(s);
    while (true) {
        int pa = -1;
        std::array<int, 4> ga{0, 0, 0, 0};
        if (pac_first) {
            pa = pac.act(m, s, pac_rng);
            team.act(m, s, ghost_rng, ga.data());
        } else {
            team.act(m, s, ghost_rng, ga.data());
            pa = pac.act(m, s, pac_rng);
        }
        const StepResult r = step(m, s, pa, ga.data(), H);
        e.pac_actions.push_back(pa);
        e.ghost_actions.push_back(ga);
        s = r.next;
        e.states.push_back(s);
        if (r.done) {
            e.captured = r.captured;
            break;
        }
    }
    return e;
}

bool same(const Episode& a, const Episode& b) {
    return a.states == b.states && a.pac_actions == b.pac_actions &&
           a.ghost_actions == b.ghost_actions && a.captured == b.captured;
}

} // namespace

PM_TEST(controller_call_order_irrelevant) {
    for (const char* map : {"loops_a", "vendored", "branch_a"}) {
        const Maze m = Maze::load(test::data_path(std::string("maps/") + map + ".txt"));
        for (const char* team_spec : {"G0", "G3:0.3", "G4", "G5:0.1"}) {
            for (const char* pac_spec : {"P1", "P3"}) {
                auto team = make_ghost_team(team_spec);
                auto pac = make_scripted_pacman(pac_spec);
                for (int id = 0; id < 10; id++) {
                    const Episode a = run_episode(m, *pac, *team, 5, id, 2, 100, true);
                    const Episode b = run_episode(m, *pac, *team, 5, id, 2, 100, false);
                    CHECK(same(a, b));
                }
            }
        }
    }
}

PM_TEST(determinism_same_seed_same_trajectory) {
    const Maze m = loops_a();
    int diff = 0, caps = 0;
    for (const char* team_spec : {"G0", "G2:0.2", "G5:0.3"}) {
        auto team1 = make_ghost_team(team_spec);
        auto team2 = make_ghost_team(team_spec);
        P3FleeBfs p1, p2;
        for (int id = 0; id < 30; id++) {
            const Episode a = run_episode(m, p1, *team1, 11, id, 2, 100, true);
            const Episode b = run_episode(m, p2, *team2, 11, id, 2, 100, true);
            CHECK(same(a, b));
            const Episode c = run_episode(m, p1, *team1, 12, id, 2, 100, true);
            diff += !same(a, c);
            caps += a.captured;
        }
    }
    CHECK(diff > 80); // a different seed gives a different episode (nearly always)
    CHECK(caps > 0);
}

PM_TEST(sample_start_minimum_diameter) {
    auto corridor = [](int cells) {
        std::string grid;
        for (int row = 0; row < Maze::kRows; row++) {
            std::string line(Maze::kCols, '1');
            if (row == 1) line.replace(1, cells, cells, '0');
            grid += line + '\n';
        }
        return Maze::from_text(grid, "corridor");
    };
    const Maze short_map = corridor(kMinStartDist);
    const Maze boundary = corridor(kMinStartDist + 1);
    REQUIRE(short_map.diameter() == kMinStartDist - 1);
    REQUIRE(boundary.diameter() == kMinStartDist);
    Stream rng(123);
    const auto before = rng.state();
    bool threw = false;
    try {
        sample_start(short_map, 2, rng);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    CHECK_EQ(rng.state(), before);
    State s = sample_start(boundary, kMaxGhosts, rng);
    CHECK(valid_start(boundary, s));
    for (int ghost : s.ghost)
        CHECK_EQ(boundary.dist(s.pac, ghost), kMinStartDist);
    for (int k : {0, kMaxGhosts + 1}) {
        s.k = k;
        CHECK(!valid_start(boundary, s));
    }
}

PM_TEST(sample_start_protocol_r) {
    for (const char* map : {"loops_a", "arena_pillars", "branch_a"}) {
        const Maze m = Maze::load(test::data_path(std::string("maps/") + map + ".txt"));
        for (int k = 1; k <= 4; k++) {
            Stream rng(stream_key("test-starts", k, 0));
            std::vector<long> pac_count(m.n(), 0);
            const int N = 20000;
            int coincide = 0;
            for (int i = 0; i < N; i++) {
                const State s = sample_start(m, k, rng);
                CHECK_EQ(s.k, k);
                CHECK_EQ(s.t, 0);
                CHECK(valid_start(m, s));
                for (int j = 0; j < k; j++)
                    CHECK(m.dist(s.pac, s.ghost[j]) >= 8);
                for (int j = k; j < 4; j++)
                    CHECK_EQ(s.ghost[j], -1);
                pac_count[s.pac]++;
                for (int a = 0; a < k; a++)
                    for (int b = a + 1; b < k; b++)
                        coincide += s.ghost[a] == s.ghost[b];
            }
            int seen = 0;
            for (long c : pac_count)
                seen += c > 0;
            CHECK(seen > m.n() * 9 / 10);
            if (k >= 2 && std::string(map) == "loops_a") CHECK(coincide > 0); // ghosts may coincide
        }
    }
}

PM_TEST(sample_start_matches_rejection_definition) {
    // The whole tuple is redrawn: replicate with raw draws.
    const Maze m = loops_a();
    for (int i = 0; i < 200; i++) {
        Stream a(stream_key("x", 0, i)), b(stream_key("x", 0, i));
        const State s = sample_start(m, 2, a);
        State t;
        t.k = 2;
        t.t = 0;
        while (true) {
            t.pac = static_cast<int>(b.uniform(m.n()));
            t.ghost[0] = static_cast<int>(b.uniform(m.n()));
            t.ghost[1] = static_cast<int>(b.uniform(m.n()));
            if (m.dist(t.pac, t.ghost[0]) >= 8 && m.dist(t.pac, t.ghost[1]) >= 8) break;
        }
        CHECK(s == t);
        CHECK_EQ(a.state(), b.state());
    }
}
