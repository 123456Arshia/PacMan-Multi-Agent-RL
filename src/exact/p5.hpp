// Minimax evader P5 and its perturbed variant P5-eta (plan 5.2, ARCHITECTURE.md "Scripted
// Pac-Man"), ported from experiments/2026-11-08_feasibility/stage0/stage0.cpp (p5_T, p5_key,
// p5_mask, p5_act). k = 2 only.
//
// Option value T(o) = min over the joint ghost replies (a', b') of: 1 if the reply captures
// (same cell or swap with Pac-Man's move to o), else 1 + W(o, a', b'); kP5Inf if no reply forces
// capture. P5 maximises the key T(o) * 1024 + sec(o), where sec(o) = min(d(o, g0), d(o, g1)) only
// when T(o) == kP5Inf and 0 otherwise (as in the research p5_key: the distance breaks ties only
// between unforced options), and breaks remaining ties uniformly by reservoir sampling over the
// options in the order STAY, UP, DOWN, LEFT, RIGHT (one Stream::uniform(cnt) draw per tie after
// the first, exactly where the research code calls rint(rng, cnt)).
#pragma once

#include "forced_table.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"

#include <cstdint>
#include <memory>
#include <string>

namespace pm {

inline constexpr int kP5Inf = 1 << 20;

// T(o) for Pac-Man at p moving to the option cell o, ghosts at g0, g1.
int p5_option_time(const Maze& m, const ForcedTable& w, int p, int g0, int g1, int o);
// The P5 decision key of option o (larger is better).
long long p5_option_key(const Maze& m, const ForcedTable& w, int p, int g0, int g1, int o);
// The set of P5's maximising options as a 5-bit Dir mask (P5 is uniform over it).
uint8_t p5_support(const Maze& m, const ForcedTable& w, const State& s);

class P5Policy final : public PacmanPolicy {
public:
    // eta == 0: plain P5 (draws only for ties). eta > 0: one uniform01() draw per step; if it is
    // < eta, a uniform legal option (STAY included, one uniform(count) draw over the options in
    // the order STAY, UP, DOWN, LEFT, RIGHT), otherwise P5.
    explicit P5Policy(std::shared_ptr<const ForcedTable> table, double eta = 0.0);
    int act(const Maze& m, const State& s, Stream& rng) override;
    // "P5" or "P5eta:<eta>" (%g).
    std::string name() const override;
    double eta() const { return eta_; }
    const ForcedTable& table() const { return *table_; }

private:
    std::shared_ptr<const ForcedTable> table_;
    double eta_;
};

} // namespace pm
