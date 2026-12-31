// Diagnostics of the oracle-imitation experiment (results/imitdiag/PROTOCOL.md). Additive: nothing
// here is used by pm_train / pm_eval / pm_imitate or by `pm_imit train|states|episodes`.
//
// D1  Observation sufficiency and label consistency (exact, no learning): does the network input
//     determine the state well enough to pick an action of A*(s)? (count_collisions, ObsKeyTable,
//     obs_diag_map, run_obs_diag; `pm_imit obsdiag`).
// D3  DAgger: train, roll the current policy out against P5 from fresh protocol-R starts, label
//     every visited forced state with A*(s) from the oracle tables, aggregate, continue training
//     (run_dagger; `pm_imit dagger`).
// (D2, capacity and optimisation, needs no code here: it is `pm_imit train` with the opt-in keys
// arch / width / fc / eval_every of oracle_imit.hpp.)
#pragma once

#include "oracle_imit.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace pm {

// ---------------------------------------------------------------------------------------------
// D1

// One item of a collision count: `key` identifies what the decision maker sees, `set` is the bit
// mask of the actions that are acceptable for this item (never 0).
struct KeyedSet {
    uint64_t key = 0;
    uint16_t set = 0;
};
struct CollisionStats {
    int64_t items = 0;
    int64_t groups = 0;           // distinct keys
    int64_t collision_groups = 0; // keys shared by >= 2 items
    int64_t collision_items = 0;  // items in such groups
    // Groups whose members' sets have an EMPTY common intersection (no single action is
    // acceptable for all members), and the items in them.
    int64_t conflict_groups = 0;
    int64_t conflict_items = 0;
    // Groups that hold two members with disjoint sets (a subset of the conflict groups).
    int64_t disjoint_pair_groups = 0;
    // Lower bound on the number of items any deterministic function key -> action gets wrong:
    // sum over groups of (size - max over actions of the number of members accepting it). It is
    // exact for one decision maker; 0 iff there is no conflict group.
    int64_t unavoidable = 0;
};
// Sorts `items` by key. `actions`: number of action bits used in the sets (4 or 16).
CollisionStats count_collisions(std::vector<KeyedSet>& items, int actions);

// The three observation variants of the imitation experiment.
struct ObsVariant {
    const char* name;
    bool dist_plane;
    bool egocentric;
};
inline constexpr ObsVariant kObsVariants[3] = {
    {"plain", false, false}, {"ego", false, true}, {"ego+dist", true, true}};

// 64-bit hash of the exact encoded input of ghost `slot` (rl/obs.hpp encode(): every plane float
// and the context), computed from the encoder's own output. with_time = false leaves out the time
// feature ctx[5] = (H - t)/H (the labels do not depend on t).
uint64_t obs_input_hash(const Maze& m, const State& s, int slot, int H, bool dist_plane,
                        bool egocentric, bool with_time = false);

// The same partition of inputs as obs_input_hash(with_time = false), but cheap enough to
// enumerate every state of a map. The input of ghost `slot` at (p, self, other) consists of the
// wall plane (a function of self), three one-hot planes (Pac-Man, self, the other ghost), two
// all-zero planes, the distance plane (a function of p and self) and the slot one-hot. The table
// reads all of these from the real encoder once (n^2 encode() calls): a hash of the wall plane
// per self cell, the encoded index of every cell per self cell, a hash of the distance plane per
// (p, self). key() combines them. Equality of keys is equality of inputs up to 64-bit hash
// collisions (tested against obs_input_hash).
class ObsKeyTable {
public:
    ObsKeyTable(const Maze& m, int H, bool dist_plane, bool egocentric);
    uint64_t key(int p, int self, int other, int slot) const;
    // Hash of the encoded wall plane for each self cell (all equal without the egocentric roll).
    const std::vector<uint64_t>& wall_hashes() const { return wall_; }
    int distinct_wall_planes() const;

private:
    int n_ = 0;
    bool dist_ = false;
    std::vector<uint64_t> wall_;  // [self]
    std::vector<uint16_t> pos_;   // [self * n + x]: encoded plane index of cell x
    std::vector<uint64_t> distp_; // [p * n + self]
};

// Counts over a set of states that do not depend on the observation.
struct LabelStructure {
    int64_t n = 0;
    int64_t nonproduct = 0;       // A*(s) is not the product of its two marginal sets
    int64_t marg_invalid_low = 0; // per-ghost argmax of the marginals of the uniform distribution
                                  // over A*(s), ties to the lowest index: joint action not in A*
    int64_t marg_invalid_any = 0; // some choice among the tied argmaxes is not in A*
    int64_t same_cell = 0;        // both ghosts on one cell
    int64_t same_cell_nodiag = 0; // ... and A*(s) holds no joint action (a, a): the two ghosts
                                  // must act differently although only their slot differs
    int64_t sum_optimal = 0, sum_legal = 0; // sizes of A*(s) and of the legal joint-action set
    void add(uint16_t optimal, uint16_t legal, bool same);
};

struct ObsViewStats {
    CollisionStats joint;    // key: both ghosts' inputs; sets: A*(s)
    CollisionStats ghost[2]; // key: ghost i's input; sets: its marginal set of A*(s)
    int distinct_wall_planes = 0;
};
struct ObsDiagMap {
    std::string map;
    int n = 0;
    bool wraps = false;
    LabelStructure all;        // every ordered non-terminal state with finite T
    LabelStructure traj, unif; // the labelled state set (if given), trajectory / uniform samples
    ObsViewStats view[3];      // kObsVariants order; over the same states as `all`
    std::vector<uint64_t> wall_hashes[3];
};
// Exact enumeration of one map. `labelled` may be null.
ObsDiagMap obs_diag_map(const OracleContext& c, int H, int threads,
                        const OracleDataset* labelled);

struct ObsDiagConfig {
    std::string maps;     // list file (one map per line or set lines)
    std::string data_dir; // labelled state sets (<map>.<labels>.imitds)
    std::string tables;   // sim-table cache
    std::string labels = "p5";
    std::string golden_dir;
    std::string out_dir;
    int H = 100;
    int threads = 4;
};
// Writes out_dir/obs_maps.csv, obs_collisions.csv, obs_check.txt. Returns the number of failed
// consistency checks between ObsKeyTable and obs_input_hash (0 = fine).
int run_obs_diag(const ObsDiagConfig& cfg, const std::string& root);

// ---------------------------------------------------------------------------------------------
// D3

struct DaggerConfig {
    std::string head = "shared";
    std::string obs = "ego+dist";
    std::string arch = "base";
    int width = 1;
    int fc = 64;
    std::string labels = "p5";
    uint64_t seed = 0;
    int rounds = 4;       // DAgger rounds after round 0
    int epochs0 = 40;     // round 0: epochs on the labelled state sets (cosine lr -> lr_final)
    double lr = 1e-3, lr_final = 1e-4;
    int round_epochs = 15; // rounds >= 1: epochs on the aggregate (cosine round_lr -> round_lr_final)
    double round_lr = 5e-4, round_lr_final = 1e-4;
    int batch = 256;
    int threads = 1;
    int H = 100;
    int starts_per_round = 100; // per map
    int eval_limit = 100;       // benchmark starts per map (0 = all)
    uint64_t eval_seed = 0;
    // Set file '<map> <starts> <opponent>': the maps to train on; the start files are the
    // benchmark starts (never used as DAgger starts, used for the per-round evaluation).
    std::string train_set;
    std::string data_dir, tables, out_dir, golden_dir;
    std::string init; // optional snapshot: round 0 is this model, no initial training
    // Opt-in keys of results/imitm1/PROTOCOL.md. With the defaults the run and its files are as
    // before the keys existed. Any of them adds the columns steps, samples, skipped_heldout,
    // skipped_bench to dagger_log.csv.
    // resume: write out_dir/ckpt.pt after every epoch and every round, and
    //   out_dir/dagger_states.txt after every collection; when ckpt.pt exists at the start,
    //   continue from it. The resumed run gives the same dagger_log.csv / dagger_bench.csv (but
    //   the seconds column) and the same model parameters as an uninterrupted one. A finished
    //   run can be continued with a larger `rounds`; the result equals a run that had the larger
    //   value from the start; a `rounds` below what the checkpoint already holds is refused.
    //   dagger.txt then has a line resumes=N (the starts that found a checkpoint).
    bool resume = false;
    // exclude_heldout: a visited state whose position (Pac-Man cell and the two ghost cells in
    //   any order) is a novel held-out state (flag kHeldout) of the labelled state set, or a
    //   benchmark start, is not added to the DAgger data. The episode goes on as usual. So
    //   heldout_valid stays a rate on states that were never trained on.
    bool exclude_heldout = false;
    // control_of: directory of a finished or running DAgger run (the reference). This run then
    //   collects nothing: in round r >= 1 it trains on the ORIGINAL states only, for exactly the
    //   number of gradient steps the reference made in round r (round_epochs chunks of
    //   ceil((trained states + reference agg_states of round r) / batch) steps, chunk e with the
    //   learning rate of the reference's epoch e). The passes over the original states go on
    //   across chunks and rounds (streams "imitm1-control-shuffle" / "imitm1-control-t", seed,
    //   pass). The reference's agg_states of round r is read from
    //   <control_of>/dagger_states.txt (there as soon as the reference has collected round r) or
    //   else from <control_of>/dagger_log.csv; if it is not there yet the run waits up to
    //   control_wait seconds and then throws DaggerWaiting.
    std::string control_of;
    int control_wait = 0;
    // Tests only (not in the config text): throw ImitStopped at the N-th stop point, as if the
    // process had been killed there. Stop points: after the states file of a collection, after
    // every epoch checkpoint, after the log row of a round, after the checkpoint of a round.
    int stop_after = 0;
};
// Thrown by a control run whose reference has not written the needed round yet (pm_imit: exit 3).
struct DaggerWaiting : std::runtime_error {
    using std::runtime_error::runtime_error;
};
DaggerConfig dagger_config_from(const KeyValues& kv); // throws on unknown keys
std::string dagger_config_text(const DaggerConfig& c);

struct DaggerRoundRow {
    int round = 0;
    int epochs = 0;
    int64_t new_states = 0, agg_states = 0; // DAgger states added before this round's training / total
    double train_loss = 0.0;                // last epoch of the round
    double trained_valid = 0.0;             // the original trained states (all of them)
    double heldout_valid = 0.0;             // the original novel held-out states
    double dagger_valid = 0.0;              // all aggregated DAgger states (0 if none)
    // The collection rollouts that produced this round's new states (previous round's model on
    // fresh starts): capture rate and on-policy valid rate. Round 0: none.
    int collect_episodes = 0;
    double collect_capture_rate = 0.0, collect_valid_rate = 0.0;
    // This round's model on the benchmark starts vs P5 (mean over maps / pooled decisions).
    int bench_episodes = 0;
    double bench_capture_rate = 0.0;
    int64_t bench_forced = 0;
    double bench_valid_rate = 0.0;
    double seconds = 0.0;
    // Only written with the opt-in keys of results/imitm1/PROTOCOL.md:
    int64_t steps = 0, samples = 0; // gradient steps and trained samples of this round
    // Visited forced states left out of the DAgger data (exclude_heldout).
    int64_t skipped_heldout = 0, skipped_bench = 0;
};
struct DaggerResult {
    std::vector<DaggerRoundRow> rounds;
    int64_t parameters = 0;
    double wall_seconds = 0.0;
};
// Writes out_dir/{dagger_log.csv, dagger_bench.csv, round_<r>.pt, last.pt, dagger.txt}. After a
// resume the rows of the earlier rounds in the result are read back from dagger_log.csv (six
// decimals).
DaggerResult run_dagger(const DaggerConfig& cfg, const std::string& root, bool verbose = true);

} // namespace pm
