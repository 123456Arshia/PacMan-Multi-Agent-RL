// Scripted Pac-Man policies P1-P3 (plan section 5.2). P5 lives in src/exact.
#pragma once

#include "game.hpp"
#include "maze.hpp"
#include "rng.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace pm {

struct PacmanPolicy {
    virtual ~PacmanPolicy() = default;
    // Returns a legal Dir (STAY included).
    virtual int act(const Maze& m, const State& s, Stream& rng) = 0;
    virtual std::string name() const = 0;
};

// Options are enumerated in the order STAY, UP, DOWN, LEFT, RIGHT (as in the research code);
// ties are broken uniformly by reservoir sampling (one draw per tie after the first).
inline constexpr int kPacOptionOrder[5] = {STAY, UP, DOWN, LEFT, RIGHT};

enum class PacRule : int { P1 = 1, P2 = 2, P3 = 3 };

// The policy's support as a 5-bit Dir mask; the policy is uniform over the set bits.
uint8_t pacman_support(PacRule rule, const Maze& m, const State& s);

class P1Random final : public PacmanPolicy {
public:
    int act(const Maze& m, const State& s, Stream& rng) override;
    std::string name() const override { return "P1"; }
};

// Maximise the minimum Manhattan distance from the option cell to the ghosts' current cells.
class P2FleeGeo final : public PacmanPolicy {
public:
    int act(const Maze& m, const State& s, Stream& rng) override;
    std::string name() const override { return "P2"; }
};

// As P2 with the maze (BFS) distance.
class P3FleeBfs final : public PacmanPolicy {
public:
    int act(const Maze& m, const State& s, Stream& rng) override;
    std::string name() const override { return "P3"; }
};

// "P1", "P2" or "P3"; throws std::invalid_argument otherwise.
std::unique_ptr<PacmanPolicy> make_scripted_pacman(std::string_view name);

} // namespace pm
