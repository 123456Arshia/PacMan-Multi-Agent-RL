// The three learning configurations of EXPERIMENT_PLAN 6.1 in one class.
//
//   Independent: k online networks (and k targets); network i sees only ghost i's rows of the same
//                sampled joint batch and has its own Adam optimiser.
//   Shared:      one network for all ghosts; per-ghost Double-DQN targets.
//   VDN:         one network; the team value is the sum of the ghosts' utilities.
//
// Update rules (identical code path for every arm wherever the plan allows):
//   a*_i  = argmax over LEGAL a of Q_online(o'_i, a)    (ties: lowest action index)
//   n_i   = Q_target(o'_i, a*_i)
//   IQL (Independent, Shared):
//     y_i  = r + gamma * where(done, 0, n_i)
//     loss = (1/B) sum_b (1/k) sum_i Huber(Q(o_i, a_i) - y_i)
//   VDN:
//     y    = r + gamma * where(done, 0, sum_i n_i)
//     loss = (1/B) sum_b Huber(sum_i Q(o_i, a_i) - y)
//   n-step returns (LearnerConfig::nstep = n > 1, applied identically in every arm): the batch
//   row carries R = sum_{j<m} gamma^j r_{t+j}, s' = s_{t+m}, done of the last step and
//   discount = gamma^m (build_batch; m <= n, cut at the end of the episode), and gamma above is
//   replaced by that per-row discount:
//     IQL: y_i = R + gamma^m * where(done, 0, n_i)
//     VDN: y   = R + gamma^m * where(done, 0, sum_i n_i)
//   n = 1 uses the one-step formulas above unchanged (bit-identical to the one-step learner).
//   Potential-based shaping (LearnerConfig::shaping_coef = c > 0, shaping.hpp): the batch reward
//   R (or r) is already the shaped team return R + gamma^m (1 - d) Phi(s_{t+m}) - Phi(s_t), built
//   by build_batch; it enters y exactly where R does above (once for VDN, once per ghost for IQL).
//   c = 0 (the default) evaluates no potential and is bit-identical to the unshaped learner.
//   Sight reward (LearnerConfig::sight_coef / sight_bonus, shaping.hpp): likewise already inside
//   the batch reward (a sight term of the potential, and a per-step team bonus summed over the
//   window); both enter y exactly where R does. Both 0 (the default) is bit-identical.
//   Huber with delta 1. `done` is true on CAPTURE and TIMEOUT; torch::where selects 0 for terminal
//   entries, so non-finite next values never leak into a terminal target (no 0 * inf).
//   One backward pass of the loss above, then each network's gradient is clipped to total norm
//   `grad_clip` (default 10) separately, then each network's Adam steps. For Independent the
//   gradient of network i is therefore (1/k) times the gradient of its own ghost's mean Huber
//   loss, so every ghost transition carries the same weight 1/(B k) as in Shared.
//
// Network initialisation: network i (i = 0 for Shared and VDN, 0..k-1 for Independent) is built
// immediately after torch::manual_seed(Stream(stream_key("net-init", seed, i)).next_u64() >> 32),
// i.e. the top 32 bits of the first draw of the net-init stream (LibTorch's CPU mt19937 uses only
// 32 bits of the seed). The target network is then a copy of the online network. This reseeds
// LibTorch's global CPU generator; nothing else in the learner draws from it.
//
// Observation (LearnerConfig::obs_dist_plane): false (default) = the 6-plane encoding and the
// 6-input-plane network, exactly as before the distance plane existed; true = the 7th plane
// (BFS distance field to Pac-Man, obs.hpp) and a network with 7 input planes. Every encoding the
// learner does (q_values / act) and every batch it accepts (update checks the plane count) follow
// the setting; snapshots record it in obs_spec / net_shape, and load_snapshot refuses a snapshot
// of the other setting (snapshot_obs_dist_plane() reads it from the meta data, so a loader can
// build the matching learner first).
//
// Egocentric observation (LearnerConfig::obs_egocentric, obs.hpp): every encoding the learner does
// and every batch it accepts (update checks JointBatch::egocentric) follow the setting; the network
// is unchanged (same planes, same parameters). Snapshots record it in obs_spec (kObsSpecVersionEgo,
// kObsSpecVersionDistEgo; net_shape is the plane count's), load_snapshot refuses a snapshot of the
// other setting, and snapshot_obs_egocentric() reads it from the meta data.
//
// Opt-in network variants (LearnerConfig::net_width, net_fc, combine_max, adv_scale; net.hpp,
// results/rlinit/PROTOCOL.md). With the defaults nothing changes (same networks, same snapshot
// bytes). With combine_max:
//   Q_i(o, a) = V(o) + adv_scale * (A(o, a) - max over legal a' of A(o, a'))
//   every greedy choice (act, the Double-DQN a*) is the legal argmax of the raw advantage A
//   (ties: lowest index), which is the argmax of Q in exact arithmetic and does not depend on V
//   or adv_scale. So a network whose advantage head holds the logits of a supervised policy
//   acts exactly as that policy (init_from).
// override_target (JointBatch, VDN only): the batch supplies y itself; no next-state value is
// computed.
#pragma once

#include "net.hpp"
#include "obs.hpp"
#include "replay.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"

#include <torch/torch.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace pm {

enum class Arm { Independent, Shared, VDN };

// "independent", "shared", "vdn".
const char* arm_name(Arm a);
// Accepts the names above (any letter case) and the aliases "iql", "indep", "sharedqn".
// Throws std::invalid_argument otherwise.
Arm parse_arm(std::string_view s);

struct LearnerConfig {
    Arm arm = Arm::Shared;
    int k = 2;
    int H = 100;
    double gamma = 0.99;
    double lr = 1e-4;
    double grad_clip = 10.0;
    int nstep = 1; // n-step return length (build_batch NStep{nstep, gamma, shaping_coef})
    double shaping_coef = 0.0; // potential-based shaping coefficient c (0 = off; shaping.hpp)
    double sight_coef = 0.0;   // sight potential coefficient (variant A; 0 = off; shaping.hpp)
    double sight_bonus = 0.0;  // per-step sight bonus (variant B; 0 = off; shaping.hpp)
    bool obs_dist_plane = false; // 7th observation plane: BFS distance to Pac-Man (obs.hpp)
    bool obs_egocentric = false; // roll every plane to the ghost's own cell (obs.hpp)
    uint64_t seed = 0;
    int threads = 1; // torch::set_num_threads in the constructor (if > 0)
    // Opt-in network variants (header comment). Defaults = the registered network.
    int net_width = 1;        // channel multiplier
    int net_fc = 64;          // width of the fully connected layer
    bool combine_max = false; // false: Q = V + A - mean_legal A; true: the max combine
    double adv_scale = 1.0;   // beta of the max combine (fixed, not trained; unused for mean)
    // true: conv1, conv2 and fc of the online networks get requires_grad = false, so only the
    // value and advantage heads are trained (the frozen-body control of the protocol). The
    // network, its parameters and the snapshot format are unchanged.
    bool freeze_trunk = false;
    bool variant() const { return net_width != 1 || net_fc != 64 || combine_max; }
};

// Returned by every update. Fitted values are the Q-values of the taken actions: per ghost
// (B*k values) for Independent and Shared, Q_tot (B values) for VDN.
struct UpdateStats {
    double loss = 0.0;
    double fitted_min = 0.0, fitted_max = 0.0, fitted_mean = 0.0;
    int64_t fitted_count = 0;
    double grad_norm_max = 0.0; // largest pre-clip gradient norm over the networks
    // TD error y - fitted over the batch (before the step): signed mean and mean absolute value.
    double td_mean = 0.0, td_abs_mean = 0.0;
};

// Optional detail of one update (tests, diagnostics). Tensors are detached copies.
struct UpdateDebug {
    torch::Tensor q_taken;     // [B, k] Q_i(o_i, a_i), online network before the step
    torch::Tensor next_action; // [B, k] online argmax over legal actions at s'
    torch::Tensor next_value;  // [B, k] target-network value of next_action (before masking)
    torch::Tensor fitted;      // [B, k] (Independent, Shared) or [B] Q_tot (VDN)
    torch::Tensor target;      // [B, k] y_i (Independent, Shared) or [B] y (VDN)
    torch::Tensor loss;        // scalar
    // Per network, per parameter (in parameters() order): gradient before and after clipping.
    std::vector<std::vector<torch::Tensor>> grads, clipped_grads;
    std::vector<double> grad_norm; // per network, before clipping
};

// Snapshot meta data. save_snapshot fills obs_spec, net_shape, arm, k, num_networks and
// torch_version itself; the caller supplies the rest.
struct SnapshotMeta {
    std::string format = "pm-snapshot-v1";
    std::string obs_spec, net_shape, arm;
    int64_t k = 0, num_networks = 0;
    std::string torch_version;
    std::string commit = "unknown";
    int64_t joint_step = 0, updates = 0;
    double epsilon = 0.0;
    std::string extra; // free text (for example key=value lines)
    // Network variant (LearnerConfig). Written to the file only when not the default, so a
    // default snapshot has the bytes it always had; absent fields read as the defaults.
    int64_t net_width = 1, net_fc = 64;
    std::string combine = "mean"; // "mean" | "max"
    double adv_scale = 1.0;
};

// Low-level snapshot I/O: writes `meta` exactly as given plus online networks "net0", "net1", ...
// Learner::save_snapshot is the normal entry point; this exists so tests can write a snapshot with
// deliberately wrong meta data.
void write_snapshot(const std::string& path, const SnapshotMeta& meta,
                    const std::vector<DuelingNet>& nets);
SnapshotMeta read_snapshot_meta(const std::string& path);
// The observation setting a snapshot was written with: false for obs_spec kObsSpecVersion (every
// snapshot written before the distance plane existed) and kObsSpecVersionEgo, true for
// kObsSpecVersionDist and kObsSpecVersionDistEgo. Throws std::runtime_error for any other obs_spec.
bool snapshot_obs_dist_plane(const SnapshotMeta& meta);
// Whether the snapshot's observation is egocentric: true for kObsSpecVersionEgo and
// kObsSpecVersionDistEgo, false for the two allocentric specs (every snapshot written before the
// flag existed). Throws std::runtime_error for any other obs_spec.
bool snapshot_obs_egocentric(const SnapshotMeta& meta);

class Learner {
public:
    explicit Learner(const LearnerConfig& cfg);

    const LearnerConfig& config() const { return cfg_; }
    Arm arm() const { return cfg_.arm; }
    int k() const { return cfg_.k; }
    int num_networks() const { return static_cast<int>(online_.size()); }
    int network_of(int slot) const { return cfg_.arm == Arm::Independent ? slot : 0; }
    DuelingNet& online(int net) { return online_.at(static_cast<size_t>(net)); }
    DuelingNet& target(int net) { return target_.at(static_cast<size_t>(net)); }
    const DuelingNet& online(int net) const { return online_.at(static_cast<size_t>(net)); }
    const DuelingNet& target(int net) const { return target_.at(static_cast<size_t>(net)); }
    // Input planes of the networks (obs_planes(config().obs_dist_plane)).
    int obs_planes() const { return pm::obs_planes(cfg_.obs_dist_plane); }
    // Online parameters of one network / of all networks.
    int64_t parameters_per_network() const;
    int64_t total_parameters() const;
    int64_t updates() const { return updates_; }

    // Online Q-values of every active slot: q[slot][a]. Illegal entries are finite, not masked.
    std::array<std::array<float, 4>, 4> q_values(const Maze& m, const State& s);
    // The values a greedy choice is made on: q_values for the mean combine, the raw advantages
    // for the max combine. q_out, if given, receives q_values from the same forward pass.
    std::array<std::array<float, 4>, 4> act_scores(const Maze& m, const State& s,
                                                   std::array<std::array<float, 4>, 4>* q_out =
                                                       nullptr);
    // The same for a batch through one network: [N, 4], with gradient (the Q-values, or the raw
    // advantages for the max combine). Not masked.
    torch::Tensor policy_scores(int net, const ObsBatch& ob);
    // Q-values of a batch through one online network: [N, 4] (the configured combine).
    torch::Tensor q_batch(int net, const ObsBatch& ob);

    // Actions of slots 0..k-1 (entries >= k are -1). For each ghost in slot order: draw
    // u = stream.uniform01(); if u < eps the action is legal[stream.uniform(#legal)] (legal
    // actions in increasing direction order), otherwise the greedy action, the legal action with
    // the largest Q (ties: lowest action index). The draw pattern is the same as EpsilonTeam's.
    // If q_out is given it receives q_values(m, s).
    std::array<int, 4> act(const Maze& m, const State& s, double eps, Stream& stream,
                           std::array<std::array<float, 4>, 4>* q_out = nullptr);

    // One gradient update on a joint batch (batch.k must equal k(); batch.nstep must equal
    // config().nstep; for nstep > 1 or a shaped batch, batch.gamma must equal config().gamma;
    // batch.shaping_coef, sight_coef and sight_bonus must equal config()'s; the batch's observations must have
    // obs_planes() planes).
    UpdateStats update(const JointBatch& batch, UpdateDebug* debug = nullptr);
    UpdateStats update(const Maze& m, const Replay& r, const std::vector<int64_t>& idx,
                       UpdateDebug* debug = nullptr) {
        return update(build_batch(m, r, idx, cfg_.H, nstep_options()), debug);
    }
    // The build_batch options matching this learner (including the observation setting).
    NStep nstep_options() const {
        return NStep{cfg_.nstep,          cfg_.gamma,          cfg_.shaping_coef,
                     cfg_.obs_dist_plane, cfg_.obs_egocentric, cfg_.sight_coef,
                     cfg_.sight_bonus};
    }

    // Hard copy online -> target for every network.
    void sync_target();

    // Saves the online network(s) with meta (see SnapshotMeta).
    void save_snapshot(const std::string& path, SnapshotMeta meta) const;
    // Loads online network(s) and copies them into the targets. Throws std::runtime_error, and
    // leaves the learner unchanged, if the observation spec (including the distance-plane and
    // egocentric settings), network shape, arm or k differ.
    // Adam state is not stored (snapshots are for evaluation; runs are never resumed). Loading
    // builds temporary modules, which advances LibTorch's global CPU generator.
    SnapshotMeta load_snapshot(const std::string& path);
    // The LearnerConfig a snapshot needs (arm, k, observation, network variant, adv_scale), with
    // the given H and threads. Lets a loader build the matching learner first.
    static LearnerConfig config_from_snapshot(const std::string& path, int H, int threads);

    // Initialisation from a trained model (results/rlinit/PROTOCOL.md). Needs one network (Shared
    // or VDN). Accepts
    //   * a pm-imit-x-v1 snapshot (ImitNetX, arch base, per-ghost head): conv1, conv2 and fc are
    //     copied, the 4 action logits become the advantage head, the value head is set to zero;
    //   * a pm-snapshot-v1 snapshot: as load_snapshot (adv_scale is taken from the file).
    // Online and target networks are set. Throws std::runtime_error, leaving the learner
    // unchanged, if the observation, width or fc differ. Returns a one-line description.
    std::string init_from(const std::string& path);
    // Sets the value head (weight [fc], bias) and adv_scale of the online and target network 0.
    void set_value_head(const std::vector<float>& weight, float bias, double adv_scale);
    double adv_scale() const { return cfg_.adv_scale; }

    // Full training state for resumable runs: online and target parameters, the Adam state, the
    // update counter and adv_scale. load_state throws if the archive does not fit.
    void save_state(torch::serialize::OutputArchive& ar) const;
    void load_state(torch::serialize::InputArchive& ar);

    // Greedy legal action from 4 Q-values and a 4-bit legal mask (ties: lowest index).
    static int greedy(const float* q, uint8_t legal);

private:
    std::string shape_string() const;
    LearnerConfig cfg_;
    std::vector<DuelingNet> online_, target_;
    std::vector<std::unique_ptr<torch::optim::Adam>> opt_;
    int64_t updates_ = 0;
};

} // namespace pm
