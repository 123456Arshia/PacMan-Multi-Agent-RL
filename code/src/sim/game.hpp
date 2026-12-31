// State, joint step and protocol-R starts (plan section 3.1).
#pragma once

#include "maze.hpp"
#include "rng.hpp"

#include <array>
#include <cstdint>

namespace pm {

struct State {
    int pac = -1;
    std::array<int, kMaxGhosts> ghost{-1, -1, -1, -1}; // slots 0..k-1 active, others -1
    int k = 0;
    int t = 0;
    bool operator==(const State&) const = default;
};

enum class CaptureType : int { None = 0, SameCell = 1, Swap = 2 };

struct StepResult {
    State next;
    bool captured = false;
    CaptureType type = CaptureType::None;
    bool timeout = false;
    bool done = false;
    double reward = 0.0;
};

// 4-bit mask over UP, DOWN, LEFT, RIGHT; never 0 on a valid maze cell.
uint8_t ghost_legal(const Maze& m, int cell);
// 5-bit mask over UP, DOWN, LEFT, RIGHT, STAY; bit STAY always set.
uint8_t pac_legal(const Maze& m, int cell);

// Throws std::invalid_argument if the state is malformed (k outside 1..4, cells off the
// component) or if an action is illegal. Applies all moves at once, then checks capture:
// some ghost on Pac-Man's new cell (SameCell, takes precedence), or some ghost and Pac-Man
// exchanged cells (Swap). t increases by 1; timeout = !captured && t+1 >= H.
StepResult step(const Maze& m, const State& s, int pac_action, const int* ghost_actions, int H);

// True if a ghost moving g -> gn captures Pac-Man moving p -> pn.
inline bool captures(int p, int pn, int g, int gn) {
    return gn == pn || (gn == p && g == pn);
}

// Protocol R: Pac-Man, then ghosts 0..k-1, each uniform over the n cells; the whole tuple is
// redrawn until every ghost has dist >= 8 from Pac-Man. Ghosts may coincide. t = 0.
State sample_start(const Maze& m, int k, Stream& rng);
inline constexpr int kMinStartDist = 8;

// A state is a valid protocol-R start if every active ghost is at dist >= 8 from Pac-Man.
bool valid_start(const Maze& m, const State& s);

} // namespace pm
