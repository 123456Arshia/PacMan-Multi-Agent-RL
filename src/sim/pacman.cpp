#include "pacman.hpp"

#include <climits>
#include <stdexcept>
#include <string>

namespace pm {

namespace {

// Score of option cell o: min over active ghosts of the metric (higher is better for Pac-Man).
inline int flee_score(const Maze& m, const State& s, int o, bool bfs) {
    int sc = INT_MAX;
    for (int j = 0; j < s.k; j++) {
        const int d = bfs ? m.dist(o, s.ghost[j]) : m.manhattan(o, s.ghost[j]);
        if (d < sc) sc = d;
    }
    return sc;
}

int flee_act(const Maze& m, const State& s, Stream& rng, bool bfs) {
    const uint8_t legal = pac_legal(m, s.pac);
    int best = INT_MIN, cnt = 0, choice = STAY;
    for (int dir : kPacOptionOrder) {
        if (!(legal >> dir & 1)) continue;
        const int sc = flee_score(m, s, m.neighbor(s.pac, dir), bfs);
        if (sc > best) {
            best = sc;
            cnt = 1;
            choice = dir;
        } else if (sc == best) {
            cnt++;
            if (rng.uniform(cnt) == 0) choice = dir;
        }
    }
    return choice;
}

} // namespace

uint8_t pacman_support(PacRule rule, const Maze& m, const State& s) {
    const uint8_t legal = pac_legal(m, s.pac);
    if (rule == PacRule::P1) return legal;
    const bool bfs = rule == PacRule::P3;
    int best = INT_MIN;
    uint8_t mask = 0;
    for (int dir : kPacOptionOrder) {
        if (!(legal >> dir & 1)) continue;
        const int sc = flee_score(m, s, m.neighbor(s.pac, dir), bfs);
        if (sc > best) {
            best = sc;
            mask = uint8_t(1u << dir);
        } else if (sc == best) {
            mask |= uint8_t(1u << dir);
        }
    }
    return mask;
}

int P1Random::act(const Maze& m, const State& s, Stream& rng) {
    const uint8_t legal = pac_legal(m, s.pac);
    int opts[5], no = 0;
    for (int dir : kPacOptionOrder)
        if (legal >> dir & 1) opts[no++] = dir;
    return opts[rng.uniform(no)];
}

int P2FleeGeo::act(const Maze& m, const State& s, Stream& rng) {
    return flee_act(m, s, rng, false);
}

int P3FleeBfs::act(const Maze& m, const State& s, Stream& rng) {
    return flee_act(m, s, rng, true);
}

std::unique_ptr<PacmanPolicy> make_scripted_pacman(std::string_view name) {
    if (name == "P1") return std::make_unique<P1Random>();
    if (name == "P2") return std::make_unique<P2FleeGeo>();
    if (name == "P3") return std::make_unique<P3FleeBfs>();
    throw std::invalid_argument("unknown scripted Pac-Man policy: " + std::string(name));
}

} // namespace pm
