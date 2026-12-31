#include "game.hpp"

#include <stdexcept>
#include <string>

namespace pm {

uint8_t ghost_legal(const Maze& m, int cell) {
    uint8_t mask = 0;
    for (int d = 0; d < 4; d++)
        if (m.neighbor(cell, d) >= 0) mask |= uint8_t(1u << d);
    return mask;
}

uint8_t pac_legal(const Maze& m, int cell) {
    return uint8_t(ghost_legal(m, cell) | (1u << STAY));
}

namespace {

void check_state(const Maze& m, const State& s) {
    if (s.k < 1 || s.k > kMaxGhosts) throw std::invalid_argument("step: k out of range");
    if (s.pac < 0 || s.pac >= m.n()) throw std::invalid_argument("step: Pac-Man off the maze");
    for (int j = 0; j < s.k; j++)
        if (s.ghost[j] < 0 || s.ghost[j] >= m.n())
            throw std::invalid_argument("step: ghost off the maze");
}

} // namespace

StepResult step(const Maze& m, const State& s, int pac_action, const int* ghost_actions, int H) {
    check_state(m, s);
    if (pac_action < 0 || pac_action > STAY || !(pac_legal(m, s.pac) >> pac_action & 1))
        throw std::invalid_argument("step: illegal Pac-Man action " + std::to_string(pac_action));
    StepResult r;
    r.next = s;
    r.next.pac = m.neighbor(s.pac, pac_action);
    for (int j = 0; j < s.k; j++) {
        const int a = ghost_actions[j];
        if (a < 0 || a > RIGHT || !(ghost_legal(m, s.ghost[j]) >> a & 1))
            throw std::invalid_argument("step: illegal action " + std::to_string(a) +
                                        " for ghost " + std::to_string(j));
        r.next.ghost[j] = m.neighbor(s.ghost[j], a);
    }
    bool same = false, swap = false;
    for (int j = 0; j < s.k; j++) {
        if (r.next.ghost[j] == r.next.pac)
            same = true;
        else if (r.next.ghost[j] == s.pac && s.ghost[j] == r.next.pac)
            swap = true;
    }
    r.captured = same || swap;
    r.type = same ? CaptureType::SameCell : (swap ? CaptureType::Swap : CaptureType::None);
    r.next.t = s.t + 1;
    r.timeout = !r.captured && r.next.t >= H;
    r.done = r.captured || r.timeout;
    r.reward = r.captured ? 1.0 : 0.0;
    return r;
}

State sample_start(const Maze& m, int k, Stream& rng) {
    if (k < 1 || k > kMaxGhosts) throw std::invalid_argument("sample_start: k out of range");
    // Ghosts can share an endpoint, so a single pair at the minimum distance suffices.
    if (m.diameter() < kMinStartDist)
        throw std::invalid_argument("sample_start: maze diameter is below the minimum start distance");
    State s;
    s.k = k;
    s.t = 0;
    while (true) {
        s.pac = static_cast<int>(rng.uniform(m.n()));
        for (int j = 0; j < k; j++)
            s.ghost[j] = static_cast<int>(rng.uniform(m.n()));
        if (valid_start(m, s)) return s;
    }
}

bool valid_start(const Maze& m, const State& s) {
    if (s.k < 1 || s.k > kMaxGhosts) return false;
    for (int j = 0; j < s.k; j++)
        if (m.dist(s.pac, s.ghost[j]) < kMinStartDist) return false;
    return true;
}

} // namespace pm
