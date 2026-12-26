// Observation encoder for ghost `slot` (EXPERIMENT_PLAN 3.2, ARCHITECTURE "RL module").
//
//   planes [6, 20, 29] row-major, values 0/1:
//     0 walls (Maze::wall(r, c))
//     1 Pac-Man
//     2 this ghost (slot)
//     3-5 the other slots in increasing slot order, skipping `slot`; all-zero if that slot is
//         inactive (slot >= k)
//     6 (only with the distance plane, trainer key obs_dist_plane=1): BFS distance field to
//       Pac-Man. Free cell x of the maze's component: Maze::dist(x, pac) / max(1, diameter) in
//       [0, 1] (wrap-aware, because Maze::dist follows wrap edges: a cell across a wrap edge from
//       Pac-Man is at distance 1). Walls, and free cells outside the component (unreachable),
//       are 1.0, the value of the farthest reachable cell: "blocked" reads as "far", so the
//       plane is monotone in how hard a cell is to reach. The plane is a deterministic function
//       of planes 0 and 1 (walls and Pac-Man's cell) and the maze's known wrap rule, so it adds
//       no information the ghosts did not already have; it only precomputes it.
//   ctx [6]: one-hot of `slot` (4), k/4, (H - t)/H
//
// Every encoder takes `dist_plane` (default false = the 6-plane encoding, bit-identical to the
// encoder before the distance plane existed). With it, `planes` holds obs_planes(true) = 7 planes.
//
// Egocentric observation (trainer key obs_egocentric=1; every encoder's trailing `egocentric`
// flag, default false = the allocentric encoding above, bit-identical to the encoder before the
// flag existed). For ghost `slot` at cell (r_s, c_s), EVERY plane (0-5, and 6 if present) is
// rolled circularly over the 20x29 torus so that the ghost's own cell lands at the centre cell
// (kEgoRow, kEgoCol) = (10, 14):
//     out[(r + 10 - r_s) mod 20][(c + 14 - c_s) mod 29] = in[r][c].
// The roll is a bijection (no information is lost; plane 2 is then always the single 1 at
// (10, 14) and is kept so the plane count does not change). On a borderless (wrap) maze it is
// exactly the maze's topology; on a bordered maze the outer wall rows / columns simply appear
// somewhere inside the window (still walls). ctx and the legal mask are unchanged (a translation
// does not change the meaning of UP / DOWN / LEFT / RIGHT). Centre (10, 14) is where conv1
// (3x3, stride 2, padding 1) has an output cell, (5, 7), whose receptive field is exactly the
// ghost's 3x3 neighbourhood (input rows 9-11, columns 13-15); see ALGORITHMS.md section 4.
//
// Batch builders return tensors in the row order [state b][slot i], row = b * k + i.
#pragma once

#include "sim/game.hpp"
#include "sim/maze.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace pm {

inline constexpr int kObsPlanes = 6;     // planes without the distance plane
inline constexpr int kObsPlanesDist = 7; // planes with the distance plane (channel 6)
inline constexpr int kObsRows = Maze::kRows;
inline constexpr int kObsCols = Maze::kCols;
inline constexpr int kObsPlaneCells = kObsRows * kObsCols;        // 580
inline constexpr int kObsPlaneSize = kObsPlanes * kObsPlaneCells; // 3480 floats (6 planes)
inline constexpr int kObsCtx = 6;
inline constexpr int kNumGhostActions = 4;
// Egocentric centre cell (see the header comment).
inline constexpr int kEgoRow = 10;
inline constexpr int kEgoCol = 14;

inline constexpr int obs_planes(bool dist_plane) { return dist_plane ? kObsPlanesDist : kObsPlanes; }
// Floats of one observation's planes.
inline constexpr int obs_plane_size(bool dist_plane) {
    return obs_planes(dist_plane) * kObsPlaneCells;
}

// Identify the encodings above; stored in snapshots and checked when loading. Change them whenever
// the encoding changes. kObsSpecVersion (6 planes) is the string of every snapshot written before
// the distance plane existed.
inline constexpr const char* kObsSpecVersion =
    "obs-v1 planes=6x20x29[walls,pac,self,others-by-slot-skip-self] ctx=6[slot1hot4,k/4,(H-t)/H]";
inline constexpr const char* kObsSpecVersionDist =
    "obs-v1+dist planes=7x20x29[walls,pac,self,others-by-slot-skip-self,"
    "bfsdist-to-pac/max(1,diameter);walls=1] ctx=6[slot1hot4,k/4,(H-t)/H]";
// The egocentric encodings (obs_egocentric=1): the same planes, rolled to the ghost's cell.
inline constexpr const char* kObsSpecVersionEgo =
    "obs-v1+ego planes=6x20x29[walls,pac,self,others-by-slot-skip-self] "
    "roll=self->(10,14)mod(20,29) ctx=6[slot1hot4,k/4,(H-t)/H]";
inline constexpr const char* kObsSpecVersionDistEgo =
    "obs-v1+dist+ego planes=7x20x29[walls,pac,self,others-by-slot-skip-self,"
    "bfsdist-to-pac/max(1,diameter);walls=1] roll=self->(10,14)mod(20,29) "
    "ctx=6[slot1hot4,k/4,(H-t)/H]";
inline constexpr const char* obs_spec_version(bool dist_plane, bool egocentric = false) {
    return egocentric ? (dist_plane ? kObsSpecVersionDistEgo : kObsSpecVersionEgo)
                      : (dist_plane ? kObsSpecVersionDist : kObsSpecVersion);
}

// Writes one observation. `planes` must hold obs_plane_size(dist_plane) floats and `ctx` kObsCtx
// floats; both are fully overwritten. Requires 0 <= slot < s.k <= 4 and H > 0.
void encode(const Maze& m, const State& s, int slot, int H, float* planes, float* ctx,
            bool dist_plane = false, bool egocentric = false);

// The distance plane alone (kObsPlaneCells floats, see the header comment) for Pac-Man in `pac`,
// unrolled (allocentric).
void encode_dist_plane(const Maze& m, int pac, float* plane);

// The egocentric roll of one plane for a ghost at (self_row, self_col):
// dst[(r + kEgoRow - self_row) mod 20][(c + kEgoCol - self_col) mod 29] = src[r][c].
// src and dst hold kObsPlaneCells floats each and must not overlap.
void ego_roll(const float* src, float* dst, int self_row, int self_col);

// Legal-action mask of the ghost in `slot` as 4 bools (UP, DOWN, LEFT, RIGHT).
void legal_mask(const Maze& m, const State& s, int slot, bool* out);

struct ObsBatch {
    torch::Tensor planes; // [N, 6 or 7, 20, 29] float32
    torch::Tensor ctx;    // [N, 6] float32
    torch::Tensor legal;  // [N, 4] bool
};

// Every active slot of every state: N = count * k (all states must have the same k), row b*k + i.
ObsBatch encode_batch(const Maze& m, const State* states, int64_t count, int H,
                      bool dist_plane = false, bool egocentric = false);
// One slot of every state: N = count, row b.
ObsBatch encode_batch_slot(const Maze& m, const State* states, int64_t count, int slot, int H,
                           bool dist_plane = false, bool egocentric = false);
inline ObsBatch encode_batch(const Maze& m, const std::vector<State>& states, int H,
                             bool dist_plane = false, bool egocentric = false) {
    return encode_batch(m, states.data(), static_cast<int64_t>(states.size()), H, dist_plane,
                        egocentric);
}

// Rows of `b` for slot `slot` when b holds k slots per state (rows slot, slot + k, ...).
ObsBatch select_slot(const ObsBatch& b, int k, int slot);

} // namespace pm
