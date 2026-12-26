// Gate G2 (EXPERIMENT_PLAN 7.1): can the CNN-lite network represent the discounted-optimal ghost
// team against P5? Supervised imitation of the canonical optimal policy.
//
// Labels: the pm-disc v1 file written by `pm_exact --mode disc --store-h all --disc-out FILE`
// (value V_h and the 16-bit optimal joint-action mask per ordered state (p, g0, g1) and steps
// left h). The file must match the config: map hash, k = 2, H, gamma, Pac-Man spec and P5 table
// hash, with every h in 1..H stored.
//
// States: the canonical optimal policy (in state s at time t, with h = H - t steps left, the
// lowest joint index of mask_h(s); joint index j = a0 + 4 a1) is run against the opponent from
// `starts` protocol-R starts, start i drawn from Stream(stream_key("imitate-starts", seed, i))
// (redrawn while equal to a tuple of exclude_starts or its slot-swapped twin), Pac-Man drawing
// from Stream("imitate-env", seed, i). Every visited pre-step state s_0..s_{T-1} is a sample with
// per-ghost labels a0 = j & 3, a1 = j >> 2 (consistent because both come from one joint action).
// Start i is held out when i % holdout_every == 0; all of its states are held-out samples.
//
// Training: one Shared network (CNN-lite, slot one-hot in the context) initialised like learner
// seed `seed` (net-init stream). Each epoch visits the training states in an order from
// Stream("imitate-shuffle", seed, epoch) (Fisher-Yates); a batch of `batch` states gives
// batch * k ghost rows; loss = mean cross-entropy of the network's Q-values with illegal actions
// set to -1e9, Adam with learning rate lr, no gradient clipping.
//
// Reported after every epoch, on the held-out states:
//   inset   fraction of states where the decentralised greedy joint action (each ghost's argmax
//           over its legal actions, ties to the lowest index) lies in the optimal set mask_h(s)
//   regret  mean of V_h(s) - Q_h(s, greedy joint action), with
//           Q_h(s, j) = sum_o P(o) [capture ? 1 : gamma V_{h-1}(s')] recomputed from the file
//   ghost_acc  per-ghost agreement with the canonical labels
// and, at the end, the capture rate of the greedy network (eval eps 0) executed on the validation
// starts against the opponent with the evaluator's eval-ties streams (seed eval_seed).
// Pass (G2): inset >= 0.95 and validation capture >= 0.90.
//
// Observation: obs_dist_plane=1 adds the 7th (distance-to-Pac-Man) plane exactly as the trainer
// key does (obs.hpp); the snapshot records it and pm_eval loads it with the matching network.
// obs_egocentric=1 likewise selects the egocentric (rolled-to-self) observation.
//
// Configuration (key=value, ImitateConfig below). Defaults are sized to finish in well under an
// hour on 4 threads (measured: see the module report); the plan's full size is starts=50000,
// epochs=20.
//
// Outputs in out_dir: imitate_log.csv (per epoch), val_episodes.csv, imitation.pt (snapshot,
// arm "shared", loadable with pm_eval --policy snapshot:...), imitate.txt (summary, config,
// hashes, timings).
#pragma once

#include "evaluate.hpp"
#include "trainer.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace pm {

struct ImitateConfig {
    std::string map = "loops_a";
    std::string opponent = "P5";
    int H = 100;
    double gamma = 0.99;
    uint64_t seed = 0;
    int starts = 20000;
    int holdout_every = 10;
    int epochs = 10;
    int batch = 128; // states per batch (k ghost rows each)
    double lr = 1e-3;
    int threads = 4;
    std::string val_file = "maps/starts/loops_a_val.txt";
    int val_limit = 0;
    uint64_t eval_seed = 0;
    std::string exclude_starts = "maps/starts/loops_a_val.txt,maps/starts/loops_a_test.txt";
    std::string out_dir = "runs/imitate";
    std::string golden_dir = "configs";
    double pass_inset = 0.95;
    double pass_capture = 0.90;
    bool obs_dist_plane = false; // 7th observation plane (obs.hpp); false = 6 planes
    bool obs_egocentric = false; // egocentric observation (obs.hpp); false = allocentric
};

ImitateConfig imitate_config_from(const KeyValues& kv); // throws on unknown keys
std::string imitate_config_text(const ImitateConfig& c);

struct ImitateEpoch {
    int epoch = 0;
    double train_loss = 0.0, train_ghost_acc = 0.0;
    double heldout_loss = 0.0, heldout_ghost_acc = 0.0, heldout_inset = 0.0, heldout_regret = 0.0;
    double seconds = 0.0;
};

struct ImitateResult {
    int64_t train_starts = 0, heldout_starts = 0;
    int64_t train_states = 0, heldout_states = 0;
    double canonical_capture = 0.0;     // canonical policy on the imitation starts
    double canonical_val_capture = 0.0; // canonical policy on the validation starts
    double canonical_val_rmst = 0.0;
    double value_check_max_err = 0.0; // max |max_j Q_h(s, j) - V_h(s)| over held-out states
    std::vector<ImitateEpoch> epochs;
    EvalSummary val; // greedy network on the validation starts
    bool pass = false;
    double data_seconds = 0.0, train_seconds = 0.0, wall_seconds = 0.0;
};

// Test hook: on_batch sees every encoded batch of run_imitation (heldout = false: a training
// batch; true: a held-out evaluation batch) with the cnt states it encodes, in row order (row
// b * k + slot is state st[b], ghost slot). Not called when unset; does not change the run.
struct ImitateHooks {
    std::function<void(bool heldout, const State* st, int64_t cnt, const ObsBatch& batch)> on_batch;
};

ImitateResult run_imitation(const ImitateConfig& cfg, const std::string& labels_path,
                            const std::string& root, bool verbose = true,
                            const ImitateHooks* hooks = nullptr);

} // namespace pm
