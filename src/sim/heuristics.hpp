// Scripted ghost teams G0-G5 (plan section 5.3), ported from
// experiments/2026-11-08_feasibility/heuristics/sim.cpp (G0-G4) and stage0/stage0.cpp (G5).
// Only the random-number calls differ from the research code: ties use reservoir sampling with
// pm::Stream::uniform(cnt) == 0 in the same places where the research code used rint(rng, cnt).
#pragma once

#include "game.hpp"
#include "maze.hpp"
#include "rng.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace pm {

struct GhostTeamPolicy {
    virtual ~GhostTeamPolicy() = default;
    // Writes a legal ghost action (UP..RIGHT) for each active slot 0..k-1 into out.
    virtual void act(const Maze& m, const State& s, Stream& rng, int* out) = 0;
    virtual std::string name() const = 0;
};

enum class GhostRule : int { G0 = 0, G1 = 1, G2 = 2, G3 = 3, G4 = 4, G5 = 5 };

// G0 uniform legal move per ghost.
// G1 each ghost: argmin Manhattan distance from the move's cell to Pac-Man.
// G2 each ghost: argmin BFS distance from the move's cell to Pac-Man.
// G3 joint move minimising (|S|, sum of BFS distances to Pac-Man), where |S| is the number of
//    cells strictly closer to Pac-Man than to every ghost's new cell.
// G4 ghost 0 chases (G2); ghost j >= 1 targets a cell at distance min(j, d(p, g_j)) from Pac-Man
//    that maximises the distance to its nearest teammate, then minimises its own distance
//    (target = Pac-Man if that cell is the ghost's own cell), then steps along a shortest path.
// G5 G3 if it reduces |S| below the current |S|; otherwise the nearest ghost (lowest slot on
//    ties) takes a G2 step and the other ghosts jointly minimise (|S|, sum of their distances).
class HeuristicTeam final : public GhostTeamPolicy {
public:
    explicit HeuristicTeam(GhostRule rule) : rule_(rule) {}
    void act(const Maze& m, const State& s, Stream& rng, int* out) override;
    std::string name() const override;
    GhostRule rule() const { return rule_; }

private:
    GhostRule rule_;
};

// Each ghost independently: one uniform01() draw; if it is < eps, a uniform legal move (one more
// draw) replaces the base move. The base team acts first, then ghosts 0..k-1 draw in order.
// The draws are made for every eps, including 0, so the stream use does not depend on eps.
class EpsilonTeam final : public GhostTeamPolicy {
public:
    EpsilonTeam(std::shared_ptr<GhostTeamPolicy> base, double eps);
    void act(const Maze& m, const State& s, Stream& rng, int* out) override;
    std::string name() const override;
    double eps() const { return eps_; }
    const GhostTeamPolicy& base() const { return *base_; }

private:
    std::shared_ptr<GhostTeamPolicy> base_;
    double eps_;
};

// "G0".."G5" or "G<i>:<eps>" (wrapped in EpsilonTeam). Throws std::invalid_argument otherwise.
std::shared_ptr<GhostTeamPolicy> make_ghost_team(std::string_view spec);

// Exact team-action distribution of a rule. Joint index = sum_j a_j * 4^j over slots 0..k-1.
struct JointProb {
    uint16_t joint;
    double p;
};
// Entries sorted by joint index, merged, probabilities summing to 1.
std::vector<JointProb> team_distribution(GhostRule rule, const Maze& m, const State& s);
// Distribution of EpsilonTeam(base, eps) given the base distribution.
std::vector<JointProb> epsilon_distribution(const std::vector<JointProb>& base, double eps,
                                            const Maze& m, const State& s);

inline int joint_action(uint16_t joint, int slot) {
    return (joint >> (2 * slot)) & 3;
}

// Number of cells c with d(p, c) < min_j d(x_j, c) (Pac-Man's strict Voronoi region).
int voronoi_count(const Maze& m, int p, const int* x, int k);

} // namespace pm
