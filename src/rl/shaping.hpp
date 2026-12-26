// Potential-based reward shaping (Ng, Harada and Russell 1999; docs/ALGORITHMS.md section 6).
//
// Trainer keys shaping_coef = c >= 0 (0 = off, the default) and shaping_potential (only "bfs").
//
//   Phi(s) = - c * ( sum_{i<k} d(g_i, p) ) / ( k * D(map) )   for a non-terminal s,
//   Phi(s) = 0                                                for every terminal s (CAPTURE, TIMEOUT),
//
// with d the maze's wrap-aware BFS distance (Maze::dist, the distance P3 and the heuristics use) and
// D(map) = Maze::diameter() the largest BFS distance on the map, so Phi lies in [-c, 0]. The shaped
// one-step reward is r'_t = r_t + gamma Phi(s_{t+1}) - Phi(s_t); over an n-step window of m steps it
// telescopes to
//
//   R' = R + gamma^m Phi(s_m) - Phi(s_0),   Phi(s_m) = 0 when the window ends at a terminal,
//
// which build_batch adds at sample time from the stored positions and the entry's map index (the
// replay keeps the true reward r; logged statistics never see the shaping term). The term is a
// team quantity: it enters the team return once, which every arm then uses as it uses r.
//
// Sight reward (trainer keys sight_coef and sight_bonus, both 0 = off; ALGORITHMS.md section 6).
// Ghost g SEES Pac-Man p (line_of_sight) iff they are in the same row or the same column and every
// cell strictly between them along that line is free; on a borderless map the line may pass
// through a wrap edge. sight(s) = (number of ghosts that see Pac-Man) / k, a team quantity in
// [0, 1]. Two variants use it:
//
//   A  sight_coef = c_s > 0, potential-based: Phi(s) += c_s * sight(s) (a term in [0, c_s]; the
//      total potential is the bfs term plus this one, Phi(terminal) = 0, same telescoping).
//      Leaves the optimal policy unchanged.
//   B  sight_bonus = b > 0, a plain per-step team reward: r'_t = r_t + b * sight(s_{t+1}) for a
//      non-terminal s_{t+1} (0 at CAPTURE and TIMEOUT). NOT potential-based: it can change the
//      optimal policy (the team can collect it by keeping Pac-Man in view instead of catching it).
//
// Both are added at sample time by build_batch; the replay and every logged statistic keep the
// true reward.
#pragma once

#include "sim/game.hpp"
#include "sim/maze.hpp"

#include <string>
#include <string_view>

namespace pm {

enum class ShapingPotential { Bfs };

// "bfs".
const char* shaping_potential_name(ShapingPotential p);
// Accepts "bfs" (exact). Throws std::invalid_argument otherwise.
ShapingPotential parse_shaping_potential(std::string_view s);

// Phi(s) of a NON-terminal state s (the caller uses 0 for terminal states): -coef times the mean
// ghost-to-Pac-Man BFS distance over the active slots, divided by the map diameter. Returns exactly
// 0.0 when coef == 0 or the diameter is 0 (single-cell map).
double shaping_potential(const Maze& m, const State& s, double coef);

// True iff a ghost at cell g sees Pac-Man at cell p on m: g == p, or p is reached by walking from
// g in one of the four directions with Maze::neighbor (so through free cells only, and across a
// wrap edge where the simulator has one) before a wall, the grid border without a wrap edge, or g
// itself again (a row or column that is a closed loop). Symmetric in g and p. O(rows + cols).
bool line_of_sight(const Maze& m, int g, int p);

// Number of the s.k ghosts that see Pac-Man, and that number divided by k (0 if k <= 0).
int sight_count(const Maze& m, const State& s);
double sight_fraction(const Maze& m, const State& s);

// The sight term of the potential of a NON-terminal state: coef * sight(s), in [0, coef]. Returns
// exactly 0.0 when coef == 0 (no line of sight is evaluated).
double sight_potential(const Maze& m, const State& s, double coef);

// The shaped return of a window: R + gamma_m * (terminal ? 0 : phi_m) - phi_0, in double.
inline double shaped_return(double R, double gamma_m, bool terminal, double phi_0, double phi_m) {
    return R + gamma_m * (terminal ? 0.0 : phi_m) - phi_0;
}

} // namespace pm
