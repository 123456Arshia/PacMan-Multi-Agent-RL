// Oracle policy, oracle rollouts and labelled state sets for the imitation experiment
// (results/imit/PROTOCOL.md, sections "Oracle" and "Data"). k = 2. No LibTorch.
//
// Oracle policy: in a state with a forced capture, a joint action drawn uniformly from A*(s)
// (sim_table.hpp); one Stream::uniform(|A*|) draw per step. Outside the forced set (possible only
// against an evader the table gives no guarantee for) a uniformly random legal joint action, one
// uniform(#legal) draw.
//
// Rollout order of draws, per step: Pac-Man first, then the ghost team; exactly the evaluator's
// order (rl/evaluate.hpp), so a rollout from start id i with Stream(stream_key("eval-ties", seed,
// i)) is comparable with pm_eval episode i.
//
// Labelled state set of one map (OracleDataset), fixed by keyed streams (purpose strings carry the
// map name; `seed` is the data seed):
//   trajectory states (kind 0): start i = 0, 1, ... is protocol R from
//       Stream("imit-traj-start-<map>", seed, i), redrawn from the same stream while it is an
//       excluded start (or its slot-swapped twin) or not forced; the oracle policy plays against
//       evader traj_evaders[i % size] with Stream("imit-traj-env-<map>", seed, i); every pre-step
//       state s_0 .. s_{T-1} is a sample. Starts are added until traj_states samples exist (the
//       last trajectory is cut). Start i is held out when holdout_every > 0 and
//       i % holdout_every == 0: all of its states are held-out samples.
//   uniform states (kind 1): sample i is drawn from Stream("imit-unif-<map>", seed, i): (p, g0,
//       g1) uniform over the n^3 ordered tuples, redrawn until non-terminal and forced. Held out
//       when i % holdout_every == 0.
//   A held-out sample whose position (p, {g0, g1}) also occurs among the training samples gets
//   heldout = kHeldoutSeen (2) instead of kHeldout (1): it is not trained on either, but the
//   position is, so it does not count as "never trained on" (slot-swapped twins included). The
//   training distribution is left untouched. On-trajectory, these are mostly the frequently
//   visited states close to capture, so the strict held-out set (flag 1) under-represents them;
//   flags 1 and 2 together are the unbiased sample of the states of the held-out starts.
//   Time feature: the tables are stationary, so the stored t is independent of T:
//       t = Stream("imit-t-<map>", seed, sample index).uniform(H).
// Each sample stores T(s), the legal and optimal joint-action masks and the regret of every joint
// action (steps lost against the option set of the table, capped).
#pragma once

#include "forced_table.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"
#include "sim/startset.hpp"
#include "sim_table.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pm {

inline constexpr uint8_t kRegretIllegal = 255; // joint action illegal
inline constexpr uint8_t kRegretInf = 254;     // some branch leaves the forced set
inline constexpr uint8_t kRegretCap = 250;     // finite regrets are stored as min(regret, cap)

inline constexpr uint8_t kHeldout = 1;     // held out and its position is not trained on
inline constexpr uint8_t kHeldoutSeen = 2; // held-out draw whose position is also a training sample

struct OracleSample {
    uint16_t p = 0, g0 = 0, g1 = 0;
    uint16_t T = 0;       // T(s) >= 1
    uint16_t optimal = 0; // A*(s), bit j = a0 + 4 a1
    uint16_t legal = 0;
    uint8_t kind = 0;    // 0 trajectory, 1 uniform
    uint8_t heldout = 0; // 0 trained on; kHeldout; kHeldoutSeen (see the header comment)
    uint8_t t = 0;       // time feature (see the header comment)
    uint8_t pad = 0;
    uint8_t regret[16] = {};
};
static_assert(sizeof(OracleSample) == 32);

// The tables of one map as the oracle needs them. `w` is required for EvaderSet::P5 tables (the
// support comes from p5_support()) and for P5 evaders.
struct OracleContext {
    const Maze& m;
    const SimTable& t;
    std::shared_ptr<const ForcedTable> w;

    uint8_t options(const State& s) const { return evader_options(m, t.evader(), w.get(), s); }
    JointEval eval(const State& s) const { return sim_joint_eval(m, t, s, options(s)); }
};

OracleSample make_oracle_sample(const OracleContext& c, const State& s, int kind, bool heldout,
                                int t);

// The oracle's joint action (see the header comment). *forced, if given, is whether A*(s) was
// non-empty.
int oracle_act(const OracleContext& c, const State& s, Stream& rng, bool* forced = nullptr);

struct RolloutResult {
    bool captured = false;
    int T = 0;              // capture step, or H on timeout
    bool left_forced = false; // some visited pre-step state was not forced
};
// One episode from `start` (t reset to 0). `visited`, if given, receives the pre-step states
// s_0 .. s_{T-1}.
RolloutResult oracle_rollout(const OracleContext& c, PacmanPolicy& pac, const State& start, int H,
                             Stream& rng, std::vector<State>* visited = nullptr);

struct OracleDataConfig {
    int traj_states = 6000;
    int unif_states = 6000;
    int holdout_every = 10; // 0: nothing held out; 1: everything held out
    uint64_t seed = 0;
    int H = 100;
    std::vector<std::string> traj_evaders{"P5"};
};

struct OracleDataset {
    std::string map_name, map_sha256;
    EvaderSet labels = EvaderSet::P5;
    int H = 100;
    uint64_t seed = 0;
    int n = 0;
    // Generation counts (for the record).
    int64_t traj_starts = 0, traj_heldout_starts = 0, traj_left_forced = 0, traj_timeouts = 0;
    int64_t heldout_seen = 0; // held-out samples marked kHeldoutSeen
    std::string traj_evaders;
    std::vector<OracleSample> samples;

    void save(const std::string& path) const;
    // Throws std::runtime_error on a malformed file.
    static OracleDataset load(const std::string& path);
};

// `excluded`: start sets whose tuples (and slot-swapped twins) trajectory starts must avoid.
OracleDataset generate_oracle_dataset(const OracleContext& c, const OracleDataConfig& cfg,
                                      const std::vector<StartSet>& excluded);

} // namespace pm
