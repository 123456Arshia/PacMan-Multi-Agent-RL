// G0-G5 and P1-P3 against the research implementation (tests/research_ref.hpp) on random states.
// The RNGs differ, so the comparison is between SETS of possible moves:
//   1. production team_distribution support == research argmin set (10,000 states per map);
//   2. research sampling code (mt19937_64, verbatim) only produces moves in the production support;
//   3. production act() only produces moves in the research set;
//   4. k = 2 distributions of G2 and G5 equal the research g2_dist / g5_dist_scalar weights;
//   5. act() frequencies match team_distribution / epsilon_distribution.
#include "harness.hpp"
#include "research_ref.hpp"

#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"

#include <map>
#include <set>

using namespace pm;

namespace {

const std::vector<std::string> kMaps = {"arena_pillars", "branch_a", "choke_rooms",
                                        "loops_a",       "loops_b",  "vendored"};

struct Pair {
    Maze m;
    ref::Map r;
    std::vector<int> r2p; // research cell -> production cell
    std::vector<int> p2r;
};

Pair load_pair(const std::string& name) {
    Pair P{Maze::load(test::data_path("maps/" + name + ".txt")),
           ref::load(test::data_path("maps/"), name),
           {},
           {}};
    REQUIRE(P.m.n() == P.r.n);
    P.r2p.resize(P.r.n);
    P.p2r.resize(P.m.n());
    for (int i = 0; i < P.r.n; i++) {
        P.r2p[i] = P.m.cell_of(P.r.rr[i], P.r.cc[i]);
        REQUIRE(P.r2p[i] >= 0);
        P.p2r[P.r2p[i]] = i;
    }
    return P;
}

// Production joint -> tuple of production next cells.
std::vector<int> joint_cells(const Maze& m, const State& s, uint16_t joint) {
    std::vector<int> t(s.k);
    for (int j = 0; j < s.k; j++)
        t[j] = m.neighbor(s.ghost[j], joint_action(joint, j));
    return t;
}

std::set<std::vector<int>> support_cells(const Maze& m, const State& s,
                                         const std::vector<JointProb>& d) {
    std::set<std::vector<int>> out;
    for (const auto& e : d)
        out.insert(joint_cells(m, s, e.joint));
    return out;
}

std::set<std::vector<int>> to_prod(const Pair& P, const std::set<ref::Tuple>& rs) {
    std::set<std::vector<int>> out;
    for (const auto& t : rs) {
        std::vector<int> v(t.size());
        for (size_t j = 0; j < t.size(); j++)
            v[j] = P.r2p[t[j]];
        out.insert(v);
    }
    return out;
}

// Random state as in the research self-test: every third state has ghost 0 next to Pac-Man.
State random_state(const Maze& m, Stream& rng, int it) {
    State s;
    s.k = 1 + it % 4;
    s.t = 0;
    s.pac = static_cast<int>(rng.uniform(m.n()));
    for (int j = 0; j < s.k; j++)
        s.ghost[j] = static_cast<int>(rng.uniform(m.n()));
    if (it % 3 == 0) {
        const uint8_t mask = ghost_legal(m, s.pac);
        int d;
        do
            d = static_cast<int>(rng.uniform(4));
        while (!(mask >> d & 1));
        s.ghost[0] = m.neighbor(s.pac, d);
    }
    return s;
}

} // namespace

PM_TEST(ghost_heuristics_match_research_sets) {
    const int kStates = 10000;
    for (const auto& name : kMaps) {
        const Pair P = load_pair(name);
        Stream rng(stream_key("test-heuristics", 0, std::hash<std::string>{}(name) & 0xffff));
        ref::RNG ref_rng(12345);
        long mismatches[6] = {0, 0, 0, 0, 0, 0}, sample_bad[6] = {0, 0, 0, 0, 0, 0};
        long ties[6] = {0, 0, 0, 0, 0, 0};
        for (int it = 0; it < kStates; it++) {
            const State s = random_state(P.m, rng, it);
            int rp = P.p2r[s.pac], rg[4];
            for (int j = 0; j < s.k; j++)
                rg[j] = P.p2r[s.ghost[j]];
            for (int G = 0; G <= 5; G++) {
                const auto dist = team_distribution(static_cast<GhostRule>(G), P.m, s);
                double sum = 0;
                for (const auto& e : dist)
                    sum += e.p;
                CHECK_NEAR(sum, 1.0, 1e-12);
                const auto mine = support_cells(P.m, s, dist);
                const auto theirs = to_prod(P, ref::ghost_set(G, P.r, rp, rg, s.k));
                if (mine != theirs) mismatches[G]++;
                ties[G] += mine.size() > 1;
                // Sampling cross-checks on a subset of states.
                if (it % 25 == 0) {
                    HeuristicTeam team(static_cast<GhostRule>(G));
                    for (int rep = 0; rep < 6; rep++) {
                        int out[4], gn[4];
                        team.act(P.m, s, rng, out);
                        std::vector<int> v(s.k);
                        for (int j = 0; j < s.k; j++)
                            v[j] = P.m.neighbor(s.ghost[j], out[j]);
                        if (!theirs.count(v)) sample_bad[G]++;
                        if (G == 5)
                            ref::g5_act(P.r, rp, rg, s.k, ref_rng, gn);
                        else
                            ref::ghost_act(G, P.r, rp, rg, s.k, ref_rng, gn);
                        for (int j = 0; j < s.k; j++)
                            v[j] = P.r2p[gn[j]];
                        if (!mine.count(v)) sample_bad[G]++;
                    }
                }
            }
        }
        for (int G = 0; G <= 5; G++) {
            CHECK_EQ(mismatches[G], 0L);
            CHECK_EQ(sample_bad[G], 0L);
            std::fprintf(stderr,
                         "  %-13s G%d: %d states, set mismatches %ld, states with ties %ld\n",
                         name.c_str(), G, kStates, mismatches[G], ties[G]);
        }
    }
}

PM_TEST(g2_g5_k2_distributions_match_research_weights) {
    for (const auto& name : kMaps) {
        const Pair P = load_pair(name);
        Stream rng(stream_key("test-g5dist", 0, 0));
        int fallback = 0;
        for (int it = 0; it < 3000; it++) {
            State s = random_state(P.m, rng, it);
            if (s.k != 2) {
                s.k = 2;
                s.ghost[1] = static_cast<int>(rng.uniform(P.m.n()));
                s.ghost[2] = s.ghost[3] = -1;
            }
            int rp = P.p2r[s.pac], rg[2] = {P.p2r[s.ghost[0]], P.p2r[s.ghost[1]]};
            auto compare = [&](const std::vector<JointProb>& mine,
                               const std::vector<ref::JW>& theirs) {
                std::map<std::vector<int>, double> a, b;
                for (const auto& e : mine)
                    a[joint_cells(P.m, s, e.joint)] += e.p;
                for (const auto& e : theirs)
                    b[{P.r2p[e.a], P.r2p[e.b]}] += e.w;
                bool ok = a.size() == b.size();
                for (const auto& [key, w] : a)
                    if (!b.count(key) || std::fabs(b[key] - w) > 1e-12) ok = false;
                return ok;
            };
            const auto g5 = team_distribution(GhostRule::G5, P.m, s);
            CHECK(compare(g5, ref::g5_dist_scalar(P.r, rp, rg)));
            ref::JW buf[16];
            const int nb = ref::g2_dist(P.r, rp, rg, buf);
            CHECK(compare(team_distribution(GhostRule::G2, P.m, s),
                          std::vector<ref::JW>(buf, buf + nb)));
            // Count fallback states (G3 does not reduce |S|).
            int x[2];
            const auto g3 = team_distribution(GhostRule::G3, P.m, s);
            for (int j = 0; j < 2; j++)
                x[j] = joint_cells(P.m, s, g3[0].joint)[j];
            fallback +=
                voronoi_count(P.m, s.pac, x, 2) >= voronoi_count(P.m, s.pac, s.ghost.data(), 2);
        }
        CHECK(fallback > 0);
    }
}

PM_TEST(pacman_policies_match_research_sets) {
    for (const auto& name : kMaps) {
        const Pair P = load_pair(name);
        Stream rng(stream_key("test-pacman", 0, 0));
        ref::RNG ref_rng(99);
        long bad = 0, sample_bad = 0;
        for (int it = 0; it < 10000; it++) {
            const State s = random_state(P.m, rng, it);
            int rp = P.p2r[s.pac], rg[4];
            for (int j = 0; j < s.k; j++)
                rg[j] = P.p2r[s.ghost[j]];
            for (int Pi = 1; Pi <= 3; Pi++) {
                const uint8_t mask = pacman_support(static_cast<PacRule>(Pi), P.m, s);
                std::set<int> mine, theirs;
                for (int d = 0; d < 5; d++)
                    if (mask >> d & 1) mine.insert(P.m.neighbor(s.pac, d));
                const unsigned rm = ref::pac_mask(Pi, P.r, rp, rg, s.k);
                const auto& O = P.r.po[rp];
                for (int i = 0; i < (int)O.size(); i++)
                    if (rm >> i & 1) theirs.insert(P.r2p[O[i]]);
                if (mine != theirs) bad++;
                if (it % 10 == 0) {
                    auto pol = make_scripted_pacman("P" + std::to_string(Pi));
                    for (int rep = 0; rep < 4; rep++) {
                        const int a = pol->act(P.m, s, rng);
                        if (!(mask >> a & 1)) sample_bad++;
                        if (!mine.count(P.r2p[ref::pac_act(Pi, P.r, rp, rg, s.k, ref_rng)]))
                            sample_bad++;
                    }
                }
            }
        }
        CHECK_EQ(bad, 0L);
        CHECK_EQ(sample_bad, 0L);
    }
}

PM_TEST(act_frequencies_match_distributions) {
    const Pair P = load_pair("loops_a");
    Stream rng(stream_key("test-freq", 0, 0));
    int checked = 0;
    for (int it = 0; it < 400 && checked < 40; it++) {
        State s = random_state(P.m, rng, it);
        s.k = 2;
        s.ghost[1] = static_cast<int>(rng.uniform(P.m.n()));
        for (int G : {1, 2, 3, 4, 5}) {
            const auto base = team_distribution(static_cast<GhostRule>(G), P.m, s);
            if (base.size() < 2 && G != 3) continue;
            checked++;
            for (double eps : {0.0, 0.3}) {
                const auto dist = eps > 0 ? epsilon_distribution(base, eps, P.m, s) : base;
                EpsilonTeam team(std::make_shared<HeuristicTeam>(static_cast<GhostRule>(G)), eps);
                std::map<uint16_t, int> cnt;
                const int N = 20000;
                for (int i = 0; i < N; i++) {
                    int out[4];
                    team.act(P.m, s, rng, out);
                    cnt[uint16_t(out[0] | (out[1] << 2))]++;
                }
                double sum = 0;
                for (const auto& e : dist) {
                    sum += e.p;
                    const double f = cnt.count(e.joint) ? cnt[e.joint] / double(N) : 0.0;
                    CHECK_NEAR(f, e.p, 5 * std::sqrt(e.p * (1 - e.p) / N) + 1e-9);
                }
                CHECK_NEAR(sum, 1.0, 1e-12);
                int outside = 0;
                for (const auto& [j, c] : cnt) {
                    bool found = false;
                    for (const auto& e : dist)
                        found |= e.joint == j;
                    outside += !found;
                }
                CHECK_EQ(outside, 0);
            }
        }
    }
    CHECK(checked >= 20);
}

PM_TEST(ghost_team_factory_and_names) {
    CHECK_EQ(make_ghost_team("G0")->name(), std::string("G0"));
    CHECK_EQ(make_ghost_team("G5")->name(), std::string("G5"));
    CHECK_EQ(make_ghost_team("G5:0.3")->name(), std::string("G5:0.3"));
    CHECK_EQ(make_ghost_team("G2:0")->name(), std::string("G2:0"));
    for (const char* bad : {"G6", "X1", "G1:", "G1:abc", "G1:1.5", ""}) {
        bool threw = false;
        try {
            make_ghost_team(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
    CHECK_EQ(make_scripted_pacman("P3")->name(), std::string("P3"));
}

PM_TEST(single_legal_move_dead_ends) {
    // branch_a dead ends: every rule and EpsilonTeam must return the single legal move.
    const Maze m = Maze::load(test::data_path("maps/branch_a.txt"));
    Stream rng(stream_key("test-deadend", 0, 0));
    int dead = 0;
    for (int c = 0; c < m.n(); c++) {
        if (m.degree(c) != 1) continue;
        dead++;
        const int only = __builtin_ctz(ghost_legal(m, c));
        for (int G = 0; G <= 5; G++) {
            State s;
            s.k = 2;
            s.t = 0;
            s.ghost[0] = c;
            s.ghost[1] = static_cast<int>(rng.uniform(m.n()));
            do
                s.pac = static_cast<int>(rng.uniform(m.n()));
            while (s.pac == c);
            EpsilonTeam team(std::make_shared<HeuristicTeam>(static_cast<GhostRule>(G)), 0.5);
            for (int rep = 0; rep < 20; rep++) {
                int out[4];
                team.act(m, s, rng, out);
                CHECK_EQ(out[0], only);
            }
            for (const auto& e : team_distribution(static_cast<GhostRule>(G), m, s))
                CHECK_EQ(joint_action(e.joint, 0), only);
        }
    }
    CHECK_EQ(dead, 23);
}
