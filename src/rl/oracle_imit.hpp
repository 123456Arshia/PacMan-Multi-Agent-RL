// Supervised imitation of the simultaneous-game oracle on many maps (results/imit/PROTOCOL.md).
// Additive module: nothing here is used by pm_train / pm_eval / pm_imitate, whose behaviour is
// unchanged.
//
// Question: can the policy REPRESENT and GENERALISE the optimal two-ghost decisions, separately
// from RL exploration? Labels are the optimal joint-action SETS A*(s) of exact/sim_table.hpp,
// read from the labelled state sets of exact/oracle_data.hpp (written by pm_oracle).
//
// Models (ImitHead), all with the RL networks' encoder (conv3x3 s2 -> conv3x3 s2 -> flatten + ctx
// -> FC64 -> ReLU) and the RL observation encoders (obs.hpp):
//   Shared       "decentralized": exactly the Shared arm's network (one DuelingNet, 4 outputs per
//                ghost, slot one-hot in the context), held in a Learner.
//   Independent  "decentralized", one DuelingNet per ghost (the Independent layout).
//                pi_i(a_i | s) = softmax over ghost i's LEGAL actions of its 4 outputs,
//                pi(a0, a1) = pi_0(a0) pi_1(a1). Greedy = each ghost's own argmax over its legal
//                actions, ties to the lowest index (Learner::greedy): decentralized execution.
//   Joint        "joint" (centralized): the encoder is applied to both ghosts' observations, the
//                two 64-feature vectors are concatenated in slot order (ghost 0, ghost 1) and a
//                linear head gives 16 joint logits (j = a0 + 4 a1); illegal joint actions are
//                masked. Greedy = argmax over the legal joint actions, ties to the lowest j.
//   Loss, every head:  -log sum_{a in A*(s)} pi(a | s)   (mean over the batch).
//   For the decentralized heads this is -log sum_{(a0,a1) in A*} pi_0(a0) pi_1(a1): it rewards a
//   pair of marginals whose product lies in A*, not marginals that are individually acceptable
//   but combine into a joint action outside A*.
//
// Snapshots: Shared / Independent are ordinary pm-snapshot-v1 files of a Learner (arm "shared" /
// "independent"), so pm_eval --policy snapshot:PATH runs them unchanged. Joint snapshots carry
// format "pm-imit-joint-v1"; pm_eval refuses them ("unknown format") and ImitEvalPolicy (below,
// policy spec imit:PATH in pm_imit) runs them through the existing evaluator.
//
// Time feature: the oracle tables are stationary, so the context's (H - t)/H must carry no label
// information. Training draws t uniformly from {0..H-1} for every sample afresh in every epoch
// (stream "imit-train-t"); state metrics use the t stored with each sample (uniform, fixed);
// episodes feed the real t, which lies in the same range.
//
// Training (run_imit_training): Adam, batch 256 states, learning rate following a cosine from lr
// to lr_final over the epochs (constant within an epoch), order from Stream("imit-shuffle", seed,
// epoch) (Fisher-Yates). After every epoch the oracle-valid joint-action rate is measured on the
// VALIDATION MAPS' states and the best epoch's snapshot is kept (best.pt; ties: the earliest
// epoch); last.pt is the final epoch. Test maps are never read here.
#pragma once

#include "evaluate.hpp"
#include "exact/oracle_data.hpp"
#include "learner.hpp"
#include "trainer.hpp"

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace pm {

enum class ImitHead { Shared, Independent, Joint };
const char* imit_head_name(ImitHead h); // "shared", "independent", "joint"
ImitHead parse_imit_head(const std::string& s); // also "decentralized" = shared

// Observation variant key: "plain", "ego", "ego+dist", "dist".
void parse_imit_obs(const std::string& s, bool* dist_plane, bool* egocentric);
std::string imit_obs_name(bool dist_plane, bool egocentric);

inline constexpr const char* kImitJointFormat = "pm-imit-joint-v1";
inline constexpr int64_t kJointNetParameters = 89952;     // 6 planes: 87,888 + 128*16 + 16
inline constexpr int64_t kJointNetParametersDist = 90096; // 7 planes
const char* joint_net_shape(bool dist_plane);

struct JointNetImpl : torch::nn::Module {
    explicit JointNetImpl(int in_planes = 6);
    // planes [2B, in_planes, 20, 29], ctx [2B, 6], rows ordered [state][slot]. Returns the 16
    // joint logits [B, 16] (not masked).
    torch::Tensor forward(const torch::Tensor& planes, const torch::Tensor& ctx);
    // The per-ghost features [2B, 64].
    torch::Tensor features(const torch::Tensor& planes, const torch::Tensor& ctx);

    torch::nn::Conv2d conv1{nullptr}, conv2{nullptr};
    torch::nn::Linear fc{nullptr}, head{nullptr};
};
TORCH_MODULE(JointNet);

// Opt-in diagnostic network (results/imitdiag/PROTOCOL.md): used only when a model is configured
// with arch != "base", width != 1 or fc != 64; the default configuration never constructs it, so
// the registered imitation runs are unchanged.
//   arch "base": conv3x3(in > 16w, s2) conv3x3(16w > 32w, s2)                        -> 32w x 5 x 8
//   arch "s1"  : conv3x3(in > 16w, s1) conv3x3(16w > 32w, s2)                        -> 32w x 10 x 15
//   arch "deep": conv3x3(in > 16w, s1) conv3x3(16w > 32w, s2) conv3x3(32w > 32w, s2) -> 32w x 5 x 8
//   every conv with padding 1 and ReLU; then flatten + ctx(6) -> fc -> ReLU (per ghost).
//   head shared: Linear(fc > 4) on each ghost's features (softmax policy; no dueling streams).
//   head joint : Linear(2 fc > 16) on the two ghosts' features in slot order.
struct ImitNetXImpl : torch::nn::Module {
    ImitNetXImpl(int in_planes, const std::string& arch, int width, int fc, bool joint);
    // planes [N, in_planes, 20, 29], ctx [N, 6]. Shared: [N, 4]. Joint (rows [state][slot]):
    // [N / 2, 16]. Not masked.
    torch::Tensor forward(const torch::Tensor& planes, const torch::Tensor& ctx);
    torch::Tensor features(const torch::Tensor& planes, const torch::Tensor& ctx); // [N, fc]

    std::vector<torch::nn::Conv2d> convs;
    torch::nn::Linear fc{nullptr}, head{nullptr};
    bool joint = false;
    int fc_width = 64;
};
TORCH_MODULE(ImitNetX);
inline constexpr const char* kImitXFormat = "pm-imit-x-v1";
// "imitx-v1 head=<h> in=<planes> arch=<a> width=<w> fc=<f>"
std::string imit_x_shape(bool joint, int in_planes, const std::string& arch, int width, int fc);

struct ImitModelConfig {
    ImitHead head = ImitHead::Shared;
    bool obs_dist_plane = false;
    bool obs_egocentric = false;
    int H = 100;
    uint64_t seed = 0;
    int threads = 1;
    // Opt-in diagnostic network (ImitNetX). The defaults select the registered networks.
    std::string arch = "base"; // base | s1 | deep
    int width = 1;             // channel multiplier
    int fc = 64;               // width of the fully connected layer
    bool extended() const { return arch != "base" || width != 1 || fc != 64; }
};

// One state of some map with the time feature in s.t.
struct ImitItem {
    const Maze* m = nullptr;
    State s;
};
// Observations of both ghosts of every item, rows [item][slot] (as encode_batch, but the items may
// lie on different maps). threads > 1 encodes in parallel (the result does not depend on it).
ObsBatch encode_items(const ImitItem* items, int64_t count, int H, bool dist_plane,
                      bool egocentric, int threads = 1);

// The set loss per state: -log sum_{j : optimal[b, j]} exp(logp[b, j]). logp [B, 16] joint
// log-probabilities, optimal [B, 16] bool (A*(s), non-empty). Returns [B].
torch::Tensor imit_set_nll(const torch::Tensor& logp, const torch::Tensor& optimal);

class ImitModel {
public:
    explicit ImitModel(const ImitModelConfig& cfg);

    const ImitModelConfig& config() const { return cfg_; }
    // log pi(j | s) for the 16 joint actions, [B, 16]; illegal joint actions are about -1e9.
    // Differentiable. `ob` holds 2B rows ordered [state][slot].
    torch::Tensor joint_logp(const ObsBatch& ob, int64_t B);
    // The greedy joint action of each state (see the header comment); no gradient.
    std::vector<int> greedy(const ObsBatch& ob, int64_t B);
    // Both of the above from one forward pass (either pointer may be null).
    void evaluate(const ObsBatch& ob, int64_t B, torch::Tensor* logp, std::vector<int>* greedy);
    std::vector<torch::Tensor> parameters() const;
    int64_t num_parameters() const;

    // `extra`: free key=value text stored in the snapshot.
    void save(const std::string& path, const std::string& commit, const std::string& extra) const;
    // Reads either snapshot kind (a pm-snapshot-v1 Learner snapshot of any arm acts decentralized).
    static std::unique_ptr<ImitModel> load(const std::string& path, int H, int threads);

    Learner* learner() { return learner_.get(); }

private:
    ImitModelConfig cfg_;
    std::unique_ptr<Learner> learner_; // Shared / Independent
    JointNet joint_{nullptr};          // Joint
    ImitNetX xnet_{nullptr};           // shared / joint with cfg_.extended()
};

// The model as a ghost team for the existing evaluator. Draws one uniform01() per ghost each step
// exactly like Learner::act (below eps a uniform legal move for that ghost, else its component of
// the greedy joint action), so episodes consume the eval-ties stream as learned policies do.
class ImitEvalPolicy final : public EvalPolicy {
public:
    ImitEvalPolicy(std::unique_ptr<ImitModel> model, std::string name, std::string checkpoint);
    void act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
             std::vector<float>* q) override;
    std::string name() const override { return name_; }
    std::string checkpoint() const override { return checkpoint_; }
    ImitModel& model() { return *model_; }

private:
    std::unique_ptr<ImitModel> model_;
    std::string name_, checkpoint_;
};

// Policy specs of pm_imit: "imit:PATH" (ImitModel::load) or anything make_eval_policy accepts.
std::unique_ptr<EvalPolicy> make_imit_eval_policy(const std::string& spec, int H, int threads);

// ---------------------------------------------------------------------------------------------
// Labelled states of several maps.

struct ImitMapData {
    std::string path; // map file
    Maze maze;
    OracleDataset data;
};
// Reads the map list (one map path per line, or '<map> <starts> <opponent>' set lines; '#'
// comments) and, for each map, <data_dir>/<map name>.<labels>.imitds. Throws if a set does not
// match its map, the labels or H.
std::vector<ImitMapData> load_imit_maps(const std::string& list_file, const std::string& data_dir,
                                        const std::string& labels, int H, const std::string& root);
std::vector<std::string> read_map_list(const std::string& list_file, const std::string& root);
std::string imit_dataset_path(const std::string& data_dir, const std::string& map_name,
                              const std::string& labels);

inline constexpr int kImitRegretCap = 20; // steps; a joint action leaving the forced set counts as the cap

// Metrics of the greedy joint action over a group of labelled states.
struct StateMetrics {
    int64_t n = 0;
    int64_t valid = 0;                // greedy joint action in A*(s)
    int64_t g0_valid = 0, g1_valid = 0; // ghost i's action is part of some joint action of A*(s)
    int64_t lost = 0;                 // the greedy joint action leaves the forced set
    double regret_sum = 0.0;          // min(regret, kImitRegretCap), lost = cap
    double nll_sum = 0.0;             // -log sum_{a in A*} pi(a | s)
    double valid_rate() const { return n ? double(valid) / double(n) : 0.0; }
    double mean_regret() const { return n ? regret_sum / double(n) : 0.0; }
    void add(const StateMetrics& o);
};
struct StateGroup {
    std::string map;
    int kind = 0;    // 0 trajectory, 1 uniform
    int heldout = 0; // the sample's held-out flag: 0, kHeldout or kHeldoutSeen (oracle_data.hpp)
    StateMetrics m;
};
// "trained" / "heldout" / "heldout_seen".
const char* imit_subset_name(int heldout);
// Per (map, kind, held-out flag) metrics of every sample of `maps` (the stored t as the time
// feature). max_per_group > 0: only the first max_per_group samples of each group.
// heldout_only >= 0: only samples with that held-out flag.
std::vector<StateGroup> eval_states(ImitModel& model, const std::vector<ImitMapData>& maps,
                                    int64_t max_per_group = 0, int heldout_only = -1);
StateMetrics pool(const std::vector<StateGroup>& g, int heldout = -1, int kind = -1);

// ---------------------------------------------------------------------------------------------
// Checkpoints of resumable runs (results/imitm1/PROTOCOL.md): every parameter tensor of the
// model, the Adam state and a free key=value text. Written to <path>.tmp, synced to disk and
// renamed, so a killed process or a machine restart leaves either the old or the new file. The
// checkpoint before it is kept as imit_prev_checkpoint(path) (a hard link).
void save_imit_checkpoint(const std::string& path, const ImitModel& model,
                          torch::optim::Adam& opt, const std::string& meta);
// False if the file does not exist. Throws if it does not fit the model. A file that cannot be
// read (damaged by a machine restart): the checkpoint before it is loaded when it exists and
// *fell_back is set; else the error is thrown.
bool load_imit_checkpoint(const std::string& path, ImitModel& model, torch::optim::Adam& opt,
                          std::string* meta, bool* fell_back = nullptr);
std::string imit_prev_checkpoint(const std::string& path); // ckpt.pt -> ckpt.prev.pt
// fsync of a file or directory (nothing if it cannot be opened).
void sync_path(const std::string& path);
// Syncs `tmp`, renames it to `path` and syncs the directory.
void sync_rename(const std::string& tmp, const std::string& path);
// The record of resumes of a resumable run, out_dir/resumes.log: one line per start that found
// a checkpoint, written (and synced) when the start happens, so a start that is killed before
// its first checkpoint is counted too. imit_record_resume appends a line and returns the number
// of lines; imit_clear_resumes removes the file (a start without a checkpoint);
// imit_count_fallbacks counts the lines of starts that fell back to the previous checkpoint.
int imit_record_resume(const std::string& out_dir, const std::string& note, bool fell_back);
void imit_clear_resumes(const std::string& out_dir);
int imit_count_fallbacks(const std::string& out_dir);
// One forward and backward pass on a batch whose gradient is thrown away (no optimizer step, no
// random draw, parameters and Adam state untouched). A resumed run calls it before its first
// gradient step. Reason (measured, results/imitm1/PROTOCOL.md section 6): with 2 threads, the
// first steps of a freshly started process gave, in 8 of 70 resumes, results that differ in the
// last digits from the same steps in a process that had already computed something (the loaded
// parameters and Adam state were equal). With this pass 0 of 80 resumes differed (2 and 3
// threads). With 1 thread 0 of 40 differed without it. The cause inside LibTorch was not found.
void imit_warm_up(ImitModel& model, torch::optim::Adam& opt, const ObsBatch& ob,
                  const torch::Tensor& optimal);
// The value of `key` in a key=value text ("" if absent).
std::string imit_meta_get(const std::string& meta, const std::string& key);
// The text with ';' for every newline (a config text as one meta value).
std::string imit_one_line(const std::string& text);
// Keeps the first `lines` lines of a text file (resume: drops rows written after the checkpoint).
void truncate_text_file(const std::string& path, size_t lines);

// ---------------------------------------------------------------------------------------------
// Training.

struct ImitTrainConfig {
    std::string head = "shared";
    std::string obs = "ego";
    std::string labels = "p5";
    uint64_t seed = 0;
    int epochs = 30;
    int batch = 256;
    double lr = 1e-3;
    double lr_final = 1e-4;
    int threads = 1;
    int H = 100;
    std::string train_maps = "maps/e3/train_maps.txt";
    std::string val_maps = "maps/e3/val_set.txt";
    std::string data_dir;
    std::string out_dir;
    int64_t train_limit = 0;       // > 0: at most this many training states per map (smoke runs)
    int64_t monitor_per_group = 500; // trained-state subsample per (map, kind) for the epoch log
    // Opt-in keys of the diagnostics (results/imitdiag/PROTOCOL.md). With the defaults the run is
    // bit-identical to the trainer before the keys existed, and its config text does not list
    // them.
    std::string arch = "base"; // network (ImitModelConfig::arch)
    int width = 1;
    int fc = 64;
    int eval_every = 1; // measure the valid rates only every N-th epoch (and at the last); the
                        // other epochs log -1 for them and cannot be selected as best.pt
    // Opt-in (results/imitm1/PROTOCOL.md): write out_dir/ckpt.pt after every epoch and, when it
    // exists at the start, continue from it. The resumed run gives the same train_log.csv (but
    // the seconds column), best.pt and last.pt parameters as an uninterrupted one. train.txt
    // then has a line resumes=N. The checkpoint stores the config text and refuses another one.
    bool resume = false;
    // Tests only (not in the config text): throw ImitStopped at the N-th stop point, as if the
    // process had been killed there. Stop points: after every log row, after every checkpoint.
    int stop_after = 0;
};
struct ImitStopped : std::runtime_error {
    using std::runtime_error::runtime_error;
};
ImitTrainConfig imit_train_config_from(const KeyValues& kv); // throws on unknown keys
std::string imit_train_config_text(const ImitTrainConfig& c);
// Learning rate of 1-based epoch e.
double imit_lr(const ImitTrainConfig& c, int epoch);

struct ImitEpochRow {
    int epoch = 0;
    double lr = 0.0, train_loss = 0.0;
    double train_valid = 0.0;   // trained states (monitor subsample)
    double heldout_valid = 0.0; // train-map held-out states
    double val_valid = 0.0;     // validation-map states (the selection criterion)
    double val_regret = 0.0;
    double seconds = 0.0;
};
struct ImitTrainResult {
    int64_t train_states = 0, heldout_states = 0, val_states = 0;
    std::vector<ImitEpochRow> epochs; // epochs[0] = the untrained model
    int best_epoch = 0;
    double best_val_valid = 0.0;
    double wall_seconds = 0.0;
    int64_t parameters = 0;
};
// Writes out_dir/{train_log.csv, best.pt, last.pt, train.txt}.
ImitTrainResult run_imit_training(const ImitTrainConfig& cfg, const std::string& root,
                                  bool verbose = true);

// ---------------------------------------------------------------------------------------------
// Episodes with the existing evaluator.

// On-policy check of a ghost policy against the oracle: over the pre-step states the policy itself
// visits in its episodes, how often the state still has a forced capture (finite T), how often
// the joint action it took there is in A*(s), and how often it left the forced set.
struct OnPolicyCounts {
    int64_t steps = 0;  // all decisions
    int64_t forced = 0; // decisions in states with finite T
    int64_t valid = 0;  // of those: joint action in A*(s)
    int64_t lost = 0;   // of those: some branch of the joint action is not forced
    double valid_rate() const { return forced ? double(valid) / double(forced) : 0.0; }
};
// Wraps a policy (not owned) and scores every action it returns; the wrapped policy's draws and
// actions are untouched.
class OracleMonitorPolicy final : public EvalPolicy {
public:
    OracleMonitorPolicy(EvalPolicy& inner, const OracleContext& ctx) : inner_(inner), ctx_(ctx) {}
    void act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
             std::vector<float>* q) override;
    std::string name() const override { return inner_.name(); }
    std::string checkpoint() const override { return inner_.checkpoint(); }
    OnPolicyCounts counts;

private:
    EvalPolicy& inner_;
    const OracleContext& ctx_;
};

struct ImitEpisodeRow {
    std::string policy, map, opponent;
    int episodes = 0, captures = 0, timeouts = 0;
    double capture_rate = 0.0, rmst = 0.0;
    double mean_T_captured = 0.0;
    // Over captured episodes whose start has a finite oracle time T(start): mean of
    // T_episode - T(start).
    int excess_n = 0;
    double mean_excess = 0.0;
    int max_excess = 0;
    double seconds = 0.0;
    // Only with an oracle context: the policy's own actions along its own episodes.
    OnPolicyCounts onpolicy;
};
// T(start) per start id from a pm_oracle --starts-out CSV (rows of its first opponent); -1 = not
// forced.
std::vector<std::pair<int, int>> load_start_times(const std::string& csv_path);

// One evaluation of `policy` on a start set against `pac` (H, eval-ties seed, greedy eps 0).
// `oracle`, if given (tables of the same map), fills row.onpolicy.
ImitEpisodeRow run_imit_episodes(const Maze& m, PacmanPolicy& pac, EvalPolicy& policy,
                                 const StartSet& starts, const std::vector<std::pair<int, int>>& T,
                                 int H, uint64_t eval_seed, int limit,
                                 std::vector<EpisodeRecord>* episodes = nullptr,
                                 const OracleContext* oracle = nullptr);

} // namespace pm
