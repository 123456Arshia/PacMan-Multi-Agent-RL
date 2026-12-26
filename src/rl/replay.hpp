// Replay: ring buffer of compact joint transitions (ARCHITECTURE "RL module", plan 3.4).
//
// One entry per joint step (not per ghost): s (pac, ghosts, t), the k ghost actions, the team
// reward, s' (pac, ghosts, t), done and the capture type. Observations are never stored; batch
// tensors are rebuilt by re-encoding states (build_batch).
//
// n-step returns are formed at sampling time from consecutive stored entries (build_batch with
// NStep::n > 1); the stored entries stay one joint step each, so the buffer is identical for every
// n and every arm.
//
// Multi-map training (trainer key maps_file): every entry records the index of the maze its
// episode was played on (ReplayEntry::map, an index into the trainer's list of training maps).
// build_batch takes the list of mazes and encodes every row (observation, legal mask, next
// observation) with the maze of its own entry. Single-map training stores map = 0 throughout.
//
// Potential-based shaping (NStep::shaping_coef > 0, shaping.hpp) is also applied at sampling time,
// from the stored positions and the entry's map index: the buffer always holds the true reward r.
// The sight reward (NStep::sight_coef, NStep::sight_bonus; shaping.hpp) likewise: every step of an
// n-step window is a stored entry, so the per-step bonus of every step is recomputed from the
// stored positions.
//
// The distance plane (NStep::dist_plane, obs.hpp) is likewise computed at sampling time: obs and
// next_obs of a row get the BFS distance field to their own Pac-Man cell on the row's own maze
// (mazes[map index], the same maze for s and s'), so the buffer is the same with and without it.
//
// The egocentric roll (NStep::egocentric, obs.hpp) too: row b*k + i of obs is rolled by ghost i's
// cell in s, and of next_obs by ghost i's cell in s' (s_{t+m} for n > 1), each on the row's own
// maze.
#pragma once

#include "obs.hpp"
#include "shaping.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <vector>

namespace pm {

struct ReplayEntry {
    uint16_t pac = 0, pac2 = 0;       // Pac-Man cell at s and s'
    std::array<uint16_t, 4> ghost{};  // ghost cells at s (slots >= k unused, 0)
    std::array<uint16_t, 4> ghost2{}; // ghost cells at s'
    uint16_t t = 0, t2 = 0;           // step index of s and s'
    std::array<uint8_t, 4> act{};     // ghost actions 0..3
    float reward = 0.0f;              // true team reward r_t (shaping is added in build_batch)
    uint8_t done = 0;                 // 1 on CAPTURE or TIMEOUT
    uint8_t type = 0;                 // CaptureType
    uint16_t map = 0;                 // index of the maze (multi-map training; 0 otherwise)
};
static_assert(sizeof(ReplayEntry) <= 40, "ReplayEntry is meant to be compact");

class Replay {
public:
    Replay(int64_t capacity, int k);

    // Appends one joint transition, overwriting the oldest entry when full. s.k and s2.k must
    // equal k(); actions holds k legal ghost actions. map: index of the maze the transition was
    // played on (0..65535; build_batch's maze list).
    void push(const State& s, const int* actions, double reward, const State& s2, bool done,
              CaptureType type, int map = 0);

    int64_t size() const { return size_; }
    int64_t capacity() const { return capacity_; }
    int k() const { return k_; }
    // Number of entries ever pushed.
    int64_t pushed() const { return pushed_; }
    // Number of capture entries currently held.
    int64_t captures() const { return captures_; }

    // B storage indices drawn uniformly with replacement from [0, size()): stream.uniform(size())
    // B times, in order. Requires size() > 0. The caller passes the replay-sample stream of the
    // current update (stream_key("replay-sample", seed, update_index)).
    std::vector<int64_t> sample(int B, Stream& stream) const;

    const ReplayEntry& at(int64_t i) const { return data_[static_cast<size_t>(i)]; }
    State state(int64_t i) const;
    State next_state(int64_t i) const;
    double reward(int64_t i) const { return at(i).reward; }
    bool done(int64_t i) const { return at(i).done != 0; }
    CaptureType capture_type(int64_t i) const { return static_cast<CaptureType>(at(i).type); }
    int map_index(int64_t i) const { return at(i).map; }

    size_t bytes() const { return data_.capacity() * sizeof(ReplayEntry); }

    // Checkpoints of resumable runs: the ring position, and the whole state back in.
    int64_t next() const { return next_; }
    // entries: the first size stored entries (storage order). Throws if the sizes do not fit.
    void restore(const std::vector<ReplayEntry>& entries, int64_t next, int64_t pushed);

private:
    int64_t capacity_;
    int k_;
    std::vector<ReplayEntry> data_;
    int64_t size_ = 0, next_ = 0, pushed_ = 0, captures_ = 0;
};

// Options of build_batch (Learner::nstep_options() gives the learner's). n-step return: n = 1 is
// the one-step transition (gamma unused unless shaping is on). shaping_coef = c > 0 adds the
// potential-based shaping term of shaping.hpp to the return (0 = off: no potential is evaluated
// and the batch is bit-identical to the unshaped one). dist_plane: encode obs and next_obs with the
// 7th (distance) plane (false = the 6-plane encoding, bit-identical to the batch before it existed).
// egocentric: roll obs and next_obs to each row's ghost (obs.hpp; false = allocentric, bit-identical
// to the batch before it existed).
// sight_coef = c_s > 0 adds c_s * sight(s) to the potential (variant A); sight_bonus = b > 0 adds
// the per-step team bonus b * sight(s_{t+1}) (variant B, not potential-based); both 0 (the
// default) evaluate no line of sight and leave the batch bit-identical.
struct NStep {
    int n = 1;
    double gamma = 0.99;
    double shaping_coef = 0.0;
    bool dist_plane = false;
    bool egocentric = false;
    double sight_coef = 0.0;
    double sight_bonus = 0.0;
};

// Batch tensors for B joint transitions with k ghosts; rows of obs/next_obs are [b][slot]
// (row = b * k + i).
//
// n = 1: row b is the stored entry idx[b] unchanged: reward r_t, s' = s_{t+1}, done_t.
// n > 1: row b starts at entry i = idx[b] and walks forward over the consecutive entries
//   i, i+1, ... (ring order) for m_b steps, 1 <= m_b <= n, stopping after the first entry with
//   done (CAPTURE or TIMEOUT), after n entries, or at the newest stored entry (its successor is
//   not stored yet). Then
//     reward[b]   = sum_{j < m_b} gamma^j r_{t+j}   (team reward; summed in double)
//     next_obs[b] = s_{t+m_b}                        (s' of the last entry of the window)
//     done[b]     = done of the last entry of the window
//     discount[b] = gamma^{m_b}                      (bootstrap factor; float32)
//   obs and actions are those of entry i.
// Shaping (ns.shaping_coef = c > 0, any n): with s_0 = s of entry idx[b], s_m = next_obs[b]'s state
//   and Phi of shaping.hpp evaluated on the row's maze,
//     reward[b]  = R + gamma^m * (done[b] ? 0 : Phi(s_m)) - Phi(s_0)       (in double, then float32)
//     shaping[b] = reward[b] - R as computed in double, cast to float32  (diagnostics only)
//   with R the unshaped reward above (m = 1 and gamma = ns.gamma for n = 1). The telescoped sum
//   equals sum_{j<m} gamma^j r'_{t+j} with r'_t = r_t + gamma Phi(s_{t+1}) - Phi(s_t) and
//   Phi(terminal) = 0. The window, next_obs, done and discount do not depend on c.
// Sight reward (shaping.hpp; sight(s) = fraction of the k ghosts with line of sight to Pac-Man on
//   the row's maze):
//   A (ns.sight_coef = c_s > 0): Phi above is the total potential, Phi_bfs(s) + c_s * sight(s)
//     (Phi_bfs = 0 when shaping_coef = 0); `shaping` holds the whole potential term.
//   B (ns.sight_bonus = b > 0): with s_{t+j+1} the next state and d_{t+j} the done flag of the
//     window's j-th entry,
//       bonus[b] = sum_{j < m} gamma^j * (d_{t+j} ? 0 : b * sight(s_{t+j+1}))   (double -> float32)
//     and R above is replaced by R + bonus (so reward[b] = R + bonus + potential term). For n = 1
//     this is b * sight(s') on a non-terminal s' and needs no gamma.
//   The window, next_obs, done and discount do not depend on either.
//   Consecutive entries must be one episode's contiguous
//   steps (the trainer pushes every joint step in order): a non-terminal entry whose successor's s
//   differs from its s', or whose successor has another map index, throws std::logic_error (a
//   window never crosses episodes, hence never maps).
//
// Mazes: build_batch(m, ...) is the single-map form (every entry must have map index 0);
// build_batch(mazes, ...) encodes row b (obs, legal masks and next_obs) with
// *mazes[map index of entry idx[b]] (the window's maze; constant within the window). An entry whose
// map index is not < mazes.size() throws std::out_of_range. With one maze both forms produce the
// same tensors.
struct JointBatch {
    int64_t B = 0;
    int k = 0;
    int nstep = 1;          // NStep::n used to build the batch
    double gamma = 0.0;     // NStep::gamma (n > 1, or a potential is on; else 0, n = 1 batch)
    ObsBatch obs;           // s (6 planes, or 7 with NStep::dist_plane)
    ObsBatch next_obs;      // s' (legal = legal actions at s'), or s_{t+m_b} for n > 1
    torch::Tensor actions;  // [B, k] int64
    torch::Tensor reward;   // [B] float32 (n-step discounted sum for n > 1)
    torch::Tensor done;     // [B] bool
    torch::Tensor discount; // [B] float32 gamma^{m_b}; undefined for n = 1
    torch::Tensor steps;    // [B] int64 m_b; undefined for n = 1
    double shaping_coef = 0.0; // NStep::shaping_coef used to build the batch
    torch::Tensor shaping;     // [B] float32 potential term added to reward (bfs + sight
                               // potential); undefined if shaping_coef = sight_coef = 0
    double sight_coef = 0.0;   // NStep::sight_coef used to build the batch
    double sight_bonus = 0.0;  // NStep::sight_bonus used to build the batch
    torch::Tensor bonus;       // [B] float32 sight bonus added to reward; undefined if bonus = 0
    bool egocentric = false;   // NStep::egocentric used to build the batch
    // Optional [B] float32: the target y of the team value, given from outside (the trainer's
    // target=oracle). Undefined = the learner computes its own target. VDN only.
    torch::Tensor override_target;
};

JointBatch build_batch(const Maze& m, const Replay& r, const std::vector<int64_t>& idx, int H,
                       const NStep& ns = NStep{});
JointBatch build_batch(const std::vector<const Maze*>& mazes, const Replay& r,
                       const std::vector<int64_t>& idx, int H, const NStep& ns = NStep{});

} // namespace pm
