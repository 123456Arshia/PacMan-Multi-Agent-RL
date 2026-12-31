// Trainer (ARCHITECTURE.md "Trainer", EXPERIMENT_PLAN 6.1-6.3, 6.6, 7.2).
//
// Configuration: a text file of key=value lines ('#' starts a comment; blank lines ignored).
// Unknown keys are an error. Keys and defaults (TrainConfig below):
//
//   map=loops_a            map name (maps/<name>.txt) or a path
//   opponent=P5            P1|P2|P3|P5|P5eta:<eta> (make_pacman)
//   k=2  H=100  gamma=0.99
//   arm=vdn                independent|shared|vdn
//   seed=0                 run seed: train-starts, train-env, explore, replay-sample, net-init
//   lr=3e-4  grad_clip=10
//   steps=300000           joint environment steps
//   batch=64  replay=100000
//   warmup=5000            joint steps of uniformly random legal ghost actions (eps = 1)
//   update_every=4         one update per 4 joint steps after warm-up
//   target_every=100       hard target copy every 100 updates (400 joint steps)
//   nstep=3                n-step return length, identical in every arm (build_batch, Learner):
//                          y = sum_{j<m} gamma^j r_{t+j} + gamma^m (1 - d) Q^-(s_{t+m}, a*),
//                          m <= nstep, cut at CAPTURE / TIMEOUT; nstep=1 is one-step DQN
//   eps_start=1.0  eps_end=0.05  eps_steps=100000
//                          absolute schedule: at joint step j >= warmup (0-based),
//                          eps = eps_start + (eps_end - eps_start) * min(1, (j - warmup)/eps_steps)
//   val_every=25000        validation (and snapshot) every val_every joint steps, and after the
//                          last step if that is not a multiple; 0 disables validation
//   val_file=maps/starts/loops_a_val.txt
//   val_limit=0            > 0: only the first val_limit validation starts (tests)
//   val_eps=0              evaluation eps of the validation
//   eval_seed=0            eval-ties seed of the validation (identical across runs and arms)
//   exclude_starts=        comma list of start-set files; training starts equal to one of their
//                          tuples, or (k = 2) its slot-swapped twin, are redrawn (plan 6.4)
//   log_every=1000         train_log.csv row every log_every joint steps (and after the last)
//   div_lo=-1  div_hi=2    divergence bounds on the fitted value (diverged() below). The true
//                          value lies in [0, 1]; healthy runs overshoot to about 1.7 and
//                          undershoot to about -0.6 while learning (G5 study), so the bounds are
//                          the feasible range widened by 1 (the Huber delta) on each side
//   div_patience=1000      a run stops only when the fitted value stays outside [div_lo, div_hi]
//                          for div_patience consecutive updates (a single-batch excursion is not
//                          divergence: the G4 pilot's VDN seed 0 was stopped by one batch at
//                          Q_tot = -1.0047 with loss 0.001 while validation capture was 0.896)
//   div_hard=10            ... or immediately when a fitted value leaves [-div_hard, div_hard]
//   out_dir=runs/<name>    output directory (created; must not hold outputs of another run
//                          unless train(..., overwrite = true) / pm_train --overwrite)
//   golden_dir=configs     P5 golden files
//   threads=1              torch threads
//   snapshots=1            0: do not write validation snapshots
//   shaping_coef=0         potential-based reward shaping (shaping.hpp, ALGORITHMS.md 6); 0 = off.
//                          c > 0: the n-step return becomes R + gamma^m (1 - d) Phi(s_m) - Phi(s_0)
//                          with Phi(s) = -c * mean_i d_bfs(g_i, pac) / diameter(map) in [-c, 0]
//                          and Phi(terminal) = 0, added at sample time (build_batch); the replay,
//                          captures, train_log.csv and validation keep the true reward. The fitted
//                          values shift up by -Phi(s) in [0, c], so the divergence guard uses
//                          [div_lo, div_hi + c] and [-div_hard, div_hard + c]. c = 0 draws nothing
//                          extra and changes no value (bit-identical runs).
//   shaping_potential=bfs  the potential; only "bfs" (sum of ghost-to-Pac-Man BFS distances,
//                          wrap-aware, normalised by k and the map diameter)
//   sight_coef=0           sight reward, variant A (shaping.hpp, ALGORITHMS.md 6); 0 = off.
//                          c_s > 0 adds c_s * sight(s) to the potential, sight(s) = (ghosts with
//                          line of sight to Pac-Man: same row or column, only free cells between,
//                          wrap edges included) / k. Potential-based (Phi(terminal) = 0, the
//                          telescoping of shaping_coef), so the optimal policy is unchanged. The
//                          term is in [0, c_s] and shaped values are Q - Phi, so the divergence
//                          guard's LOWER bounds become div_lo - c_s and -div_hard - c_s.
//   sight_bonus=0          sight reward, variant B; 0 = off. b > 0 adds the per-step team reward
//                          b * sight(s_{t+1}) for a non-terminal s_{t+1} (0 at CAPTURE and
//                          TIMEOUT), summed with gamma^j over the n-step window. NOT
//                          potential-based: it can change the optimal policy (ALGORITHMS.md 6
//                          has the break-even arithmetic). The divergence guard's UPPER bounds
//                          are raised by b * sum_{j<H} gamma^j (sight_bonus_bound).
//                          Both keys: added at sample time (build_batch); the replay, captures,
//                          train_log.csv and validation keep the true reward. Both 0 evaluates no
//                          line of sight and changes no value or output (bit-identical runs; the
//                          keys appear in run.txt and the snapshot's extra only when on).
//   obs_dist_plane=0       1: a 7th observation plane (channel 6), the BFS distance field to
//                          Pac-Man: Maze::dist(x, pac) / max(1, diameter) for every free cell x
//                          (wrap-aware), 1.0 on walls (obs.hpp, ALGORITHMS.md 4). The networks
//                          then take 7 input planes (88,357 parameters instead of 88,213). The
//                          plane is computed at encoding time (acting, validation, build_batch
//                          with each row's own map); the replay is unchanged. Snapshots record it
//                          in obs_spec / net_shape (and "obs_dist_plane=1" in extra), and
//                          pm_eval snapshot:PATH builds the matching network. 0 draws nothing
//                          extra and changes no value (bit-identical runs).
//   obs_egocentric=0       1: egocentric observation (obs.hpp, ALGORITHMS.md 4): for ghost i every
//                          plane (walls, Pac-Man, self, teammates, and the distance plane if on)
//                          is rolled over the 20x29 torus so that ghost i's cell lands at the
//                          centre cell (10, 14); ctx unchanged, network unchanged. Applied at
//                          every encoding (acting, validation, build_batch: s and s' of each row
//                          by that row's own ghost position at that state, on its own map); the
//                          replay is unchanged. Snapshots record it in obs_spec ("obs-v1+ego",
//                          "obs-v1+dist+ego"; "obs_egocentric=1" in extra) and pm_eval
//                          snapshot:PATH rebuilds the matching encoder. The key appears in the
//                          canonical config text (run.txt) only when on; 0 draws nothing extra and
//                          changes no value (bit-identical runs).
//
// Opt-in keys of the RL-initialisation experiment (results/rlinit/PROTOCOL.md). With the defaults
// nothing changes: no extra stream is drawn, every output is bit-identical, and the keys appear
// in the canonical config text (run.txt) only when set.
//   net_width=1 net_fc=64  network variant (net.hpp): channels 16w / 32w, FC width
//   combine=mean           mean | max. max: Q = V + adv_scale * (A - max_legal A) (learner.hpp)
//   adv_scale=1            the fixed scale of the max combine (replaced by calibrate=1)
//   init=PATH              start the network from a model before the first step
//                          (Learner::init_from): a pm-imit-x-v1 imitation network (its action
//                          logits become the advantage head; use combine=max so that the greedy
//                          policy is exactly the imitation policy) or a pm-snapshot-v1 snapshot
//   warmup_eps=1           eps of the warm-up steps (j < warmup). 1 = uniformly random actions
//                          (the default); smaller values act with the network during warm-up
//   calibrate=0            1: when the warm-up ends (warmup joint steps done, before the first
//                          update) fit the value head and adv_scale in closed form to the real
//                          returns of the warm-up episodes (calibrate.hpp); writes calib.txt and
//                          snap_init.pt. Needs combine=max, arm vdn or shared, warmup > 0
//   calib_beta=ls          ls | floor. ls: beta = the clamped least-squares value (calibrate.hpp);
//                          floor: beta = 0.005 / g by rule and only w, b are fitted (the
//                          least-squares beta is still reported)
//   freeze_trunk=0         1: conv1, conv2 and fc are not trained; only the value and advantage
//                          heads learn (LearnerConfig::freeze_trunk)
//   snap_at=0,2000,5000    extra snapshots: after warmup + x joint steps for each x (no
//                          validation); files snap_<joint step>.pt. A run that stops with
//                          FAILED_divergence then also writes a snapshot at its last step
//   target=td              td | oracle. oracle (needs tables=, arm vdn, k = 2): the target of the
//                          team value of every batch row is the exact minimax value of the
//                          stored state and joint action from the P5 simultaneous-game table of
//                          the row's map: gamma^worst[j] if worst[j] + 1 <= H - t, else 0
//                          (sim_table.hpp, sim_joint_eval). A control, not an RL method
//   tables=DIR             sim-table cache directory (target=oracle)
//   behavior=PATH          all ghost actions come from this frozen model (ImitModel::load, with
//                          the run's eps and the explore stream as Learner::act draws it); the
//                          learner only learns from the data
//   td_log=0               1: write td_log.csv (joint_step, updates, td_mean, td_abs_mean: the
//                          signed and absolute TD error y - fitted, means over the log window)
//   ckpt_every=0           > 0: resumable run. A checkpoint (out_dir/ckpt.pt, the one before it
//                          as ckpt.prev.pt) is written at the first episode end at or after each
//                          multiple of ckpt_every joint steps: networks, Adam state, replay
//                          buffer, counters and the config text. A start that finds ckpt.pt
//                          continues from it and gives the same train_log.csv, td_log.csv and
//                          snapshots as an uninterrupted run (1 thread; rows and snapshots
//                          written after the checkpoint are redone). A checkpoint of another
//                          config is refused. run.txt then has resumes=N. Needs val_every=0 and
//                          no opponent_schedule. A start without ckpt.pt removes the outputs of
//                          a run that was killed before its first checkpoint.
//   lr=0 is accepted (no parameter moves; used to log TD errors of a fixed network).
//
// Multi-map training (all optional; without them the trainer is exactly the single-map trainer:
// no extra stream is drawn and every output except run.txt's wall-clock values is unchanged):
//   maps_file=PATH         text file listing the training maps, one per line ('#' starts a
//                          comment, blank lines ignored; an entry resolves against the list
//                          file's directory if it exists there, else like `map`). Duplicate maps
//                          (same file sha256) are an error. Episode e plays on map
//                          Stream(stream_key("train-map", seed, e)).uniform(#maps) (one draw).
//                          `map` is then only the map of the val_file validation (no val_set).
//   opponent_mix=P5:0.5,P5eta:0.1:0.25,P3:0.25
//                          per-episode opponent: comma list of spec:weight (the weight is the
//                          last ':' field, so specs may contain ':'; weights > 0, normalised).
//                          Episode e draws u = Stream(stream_key("train-opp", seed, e))
//                          .uniform01() once and takes the first entry with u * total < cumulative
//                          weight. Replaces `opponent` for training (`opponent` is then only the
//                          opponent of the val_file validation).
//   opponent_schedule=0=P1:1;300000=P1:0.5,P5eta:0.1:0.5;700000=P5:0.5,P5eta:0.1:0.25,P3:0.25
//                          opponent curriculum: ';'-separated segments '<start joint step>=<mix>',
//                          each <mix> in the opponent_mix syntax (validated the same way). The
//                          first start is 0, starts strictly increase. Piecewise constant: an
//                          episode uses the mix of the last segment with start <= the joint step
//                          at which the episode begins (the 0-based index of its first step; an
//                          episode running across a boundary keeps its opponent). The draw is the
//                          opponent_mix draw on that segment's mix (same 'train-opp' stream, one
//                          uniform01), so '0=<mix>' is bit-identical to opponent_mix=<mix>.
//                          Mutually exclusive with opponent_mix (error if both are set). The
//                          training opponents are the distinct specs of all segments, in order of
//                          first appearance (TrainResult::opp_episodes, run.txt train_opponent);
//                          run.txt also records each segment and its per-entry episode and
//                          capture counts (schedule_segment / schedule_opponent lines).
//                          train_log.csv is unchanged (the segment is a function of joint_step).
//   val_set=PATH           validation lines '<map file> <start file> <opponent spec>' ('#'
//                          comments; paths resolve like maps_file entries). Replaces val_file:
//                          each line is evaluated on its own start file with val_eps, eval_seed and
//                          val_limit exactly as pm_eval does (eval-ties streams keyed by start
//                          id); the validation capture rate is the mean over lines.
// P5 tables: one per map (shared by every opponent spec and validation line on that map), built
// through load_or_build_forced_table with the golden file of golden_dir when first needed and kept
// for the rest of the run (n^3 * 2 bytes each). Golden files are checked for existence at start.
//   table_threads=0        OpenMP threads of the P5 table builds; 0 = `threads`. The table is
//                          identical for every thread count, so this only changes build time
//                          (torch keeps `threads`).
// exclude_starts with maps_file: each start-set file applies to the training map whose sha256 its
// header names (files naming no training map are recorded in run.txt and otherwise unused).
// Replay entries carry the index of their training map (ReplayEntry::map) and batches are encoded
// with each entry's own maze (build_batch with the maze list).
//
// Relative paths (map, val_file, exclude_starts, golden_dir) are resolved against the current
// directory first and then against the repository root passed to train(); out_dir is relative to
// the current directory.
//
// Loop (one joint step j = 0, 1, ...):
//   episode e starts from protocol R with Stream(stream_key("train-starts", seed, e)) (redrawn
//   from the same stream while excluded); Pac-Man draws from Stream("train-env", seed, e); the
//   ghosts from Stream("explore", seed, e) through Learner::act (eps = 1 during warm-up, so no
//   network evaluation is needed there). The joint transition is stored (done on CAPTURE and
//   TIMEOUT at t = H). After the step, with j1 = j + 1 joint steps done: if j1 > warmup and
//   (j1 - warmup) % update_every == 0, one update on batch indices drawn from
//   Stream("replay-sample", seed, u) (u = 0-based update index); after update u + 1 with
//   (u + 1) % target_every == 0, sync_target(). The divergence check runs on every update: a
//   fitted value (per-ghost Q, or Q_tot for VDN) outside [div_lo, div_hi], or a non-finite loss,
//   writes out_dir/FAILED_divergence and stops the run (status "FAILED_divergence").
//   Validation never touches a training stream, so a shorter run is an exact prefix of a longer
//   one with the same seed.
//
// Outputs in out_dir:
//   train_log.csv  joint_step, episodes, updates, captures_last1000 (captures among the last
//                  min(1000, episodes) finished episodes), episodes_last1000, epsilon, loss (mean
//                  over the updates of the logging window), fitted_min/max/mean (over the window),
//                  grad_norm_max, replay_size, replay_captures, and for VDN util_min, util_max,
//                  util_slot_diff (per-ghost utilities of the taken actions: min, max, and mean
//                  of Q_0 - Q_1; empty otherwise). No wall-clock values, so identical runs give
//                  identical files.
//   val.csv        joint_step, updates, epsilon, episodes, capture_rate, rmst, median_T,
//                  cycle_frac, snapshot; with val_set: episodes over all lines, capture_rate and
//                  rmst the means over lines, median_T and cycle_frac over the pooled episodes,
//                  then one column capture_L<i> per line (1-based, file order)
//   val_detail.csv only with val_set: joint_step, line, map, map_sha256, starts, opponent,
//                  episodes, capture_rate, rmst, median_T, cycle_frac (one row per line)
//   snap_<joint_step>.pt  evaluation snapshot (online networks + meta; extra holds H, map,
//                  opponent, seed, lr)
//   run.txt        config, provenance (git commit and source digest at run and build time,
//                  provenance.hpp), hashes (map, P5 table, start sets), seeds, parameter
//                  counts, replay MB, hardware, start time, wall time, steps/s, status
//   FAILED_divergence  only for a failed run
#pragma once

#include "exact/sim_table.hpp"
#include "learner.hpp"
#include "provenance.hpp"
#include "replay.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/startset.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace pm {

// key=value parsing shared by the trainer and pm_imitate. Later keys override earlier ones.
using KeyValues = std::map<std::string, std::string>;
KeyValues parse_key_values(const std::string& text, const std::string& what = "config");
KeyValues load_key_values(const std::string& path);
// Applies "key=value" strings (command-line overrides).
void apply_overrides(KeyValues& kv, const std::vector<std::string>& overrides);

// Path helpers. resolve_path: absolute as is; relative: the current directory if it exists
// there, else root/path. map_file: a bare name -> root/maps/<name>.txt.
std::string resolve_path(const std::string& path, const std::string& root);
std::string map_file(const std::string& map, const std::string& root);
// git_commit(), source_digest() and provenance() (run records) are in provenance.hpp.

// Start tuples that training must not use (plan 6.4): every tuple of the added sets and, for
// k = 2, its slot-swapped twin (p, g1, g0).
class StartExclusion {
public:
    void add(const StartSet& set);
    bool contains(const State& s) const;
    size_t size() const { return keys_.size(); }

private:
    std::set<std::array<int, 1 + kMaxGhosts>> keys_;
};

// Training start of episode e: protocol R from Stream(stream_key("train-starts", seed, e)),
// redrawn from the same stream while excluded.
State draw_training_start(const Maze& m, int k, uint64_t seed, uint64_t episode,
                          const StartExclusion& excluded);

struct TrainConfig {
    std::string map = "loops_a";
    std::string opponent = "P5";
    int k = 2;
    int H = 100;
    double gamma = 0.99;
    std::string arm = "vdn";
    uint64_t seed = 0;
    double lr = 3e-4;
    double grad_clip = 10.0;
    int64_t steps = 300000;
    int batch = 64;
    int64_t replay = 100000;
    int64_t warmup = 5000;
    int64_t update_every = 4;
    int64_t target_every = 100;
    int nstep = 3;
    double eps_start = 1.0, eps_end = 0.05;
    int64_t eps_steps = 100000;
    int64_t val_every = 25000;
    std::string val_file = "maps/starts/loops_a_val.txt";
    int val_limit = 0;
    double val_eps = 0.0;
    uint64_t eval_seed = 0;
    std::string exclude_starts;
    int64_t log_every = 1000;
    double div_lo = -1.0, div_hi = 2.0;
    int64_t div_patience = 1000;
    double div_hard = 10.0;
    std::string out_dir = "runs/default";
    std::string golden_dir = "configs";
    int threads = 1;
    bool snapshots = true;
    // Multi-map training (header comment); empty = off.
    std::string maps_file;
    std::string opponent_mix;
    std::string opponent_schedule; // opponent curriculum (header comment); empty = off
    std::string val_set;
    int table_threads = 0;
    // Potential-based reward shaping (shaping.hpp); 0 = off.
    double shaping_coef = 0.0;
    std::string shaping_potential = "bfs";
    // Sight reward (shaping.hpp); 0 = off. sight_coef: potential term (variant A); sight_bonus:
    // per-step team bonus (variant B, not potential-based).
    double sight_coef = 0.0;
    double sight_bonus = 0.0;
    // Distance-to-Pac-Man observation plane (obs.hpp); false = the 6-plane observation.
    bool obs_dist_plane = false;
    // Egocentric (rolled-to-self) observation (obs.hpp); false = allocentric.
    bool obs_egocentric = false;
    // Opt-in keys of results/rlinit/PROTOCOL.md (header comment); the defaults change nothing.
    int net_width = 1, net_fc = 64;
    std::string combine = "mean";
    double adv_scale = 1.0;
    std::string init;
    double warmup_eps = 1.0;
    bool calibrate = false;
    std::string calib_beta = "ls";
    bool freeze_trunk = false;
    std::string snap_at;
    std::string target = "td";
    std::string tables;
    std::string behavior;
    bool td_log = false;
    int64_t ckpt_every = 0;
    // Tests only (not a config key): throw TrainStopped right after the N-th checkpoint of this
    // call was written, as if the process had been killed there.
    int stop_after_ckpt = 0;
};
struct TrainStopped : std::runtime_error {
    using std::runtime_error::runtime_error;
};

TrainConfig train_config_from(const KeyValues& kv);  // throws on unknown keys / bad values
std::string train_config_text(const TrainConfig& c); // canonical key=value text

// target=oracle: the exact minimax value of taking joint action `joint` (a0 + 4 a1, legal) in
// the non-terminal state s (k = 2, s.t = steps already played) against the evader of table t:
// gamma^worst if the capture is forced within the remaining H - s.t steps (worst + 1 <= H - s.t,
// worst = JointEval::worst[joint]: the forced time after this step), else 0. w: the map's
// order-(b) table (needed for a P5 table).
double oracle_joint_value(const Maze& m, const SimTable& t, const ForcedTable* w, const State& s,
                          int joint, int H, double gamma);

// The steps of snap_at (sorted, distinct, >= 0). Throws std::invalid_argument.
std::vector<int64_t> parse_snap_at(const std::string& text);

// Epsilon at 0-based joint step j (warmup_eps, default 1.0, during warm-up).
double train_epsilon(const TrainConfig& c, int64_t j);

// Divergence bounds with shaping: shaped values are Q - Phi(s) with -Phi(s) in [0, shaping_coef],
// so the upper bounds move up by shaping_coef (the lower ones do not move). Without shaping they
// are div_hi and div_hard exactly.
// Sight reward: the sight potential is in [0, sight_coef], so the LOWER bounds move down by
// sight_coef; the sight bonus adds at most sight_bonus_bound to any return, so the upper bounds
// move up by it. With both keys 0 every bound is the one above exactly.
double div_hi_effective(const TrainConfig& c);      // div_hi + shaping_coef + sight_bonus_bound
double div_hard_hi_effective(const TrainConfig& c); // div_hard + shaping_coef + sight_bonus_bound
double div_lo_effective(const TrainConfig& c);      // div_lo - sight_coef
double div_hard_lo_effective(const TrainConfig& c); // -div_hard - sight_coef
// sight_bonus * sum_{j < H} gamma^j (= sight_bonus * H for gamma = 1): the largest discounted
// bonus an episode can collect. 0 when sight_bonus = 0.
double sight_bonus_bound(const TrainConfig& c);

// The divergence check run after every update: true if the loss is not finite or a fitted value
// lies outside [div_lo_effective, div_hi_effective] (NaN fitted values count as outside).
bool diverged(const UpdateStats& st, const TrainConfig& c);

// The stopping rule built on diverged(): returns true (stop the run) if the loss or a fitted value
// is not finite, if a fitted value leaves [div_hard_lo_effective, div_hard_hi_effective], or if
// diverged() has held for div_patience consecutive updates. `streak` carries the count of consecutive diverged()
// updates between calls (start at 0). div_patience = 1 and a large div_hard give the old one-update rule.
bool divergence_stop(const UpdateStats& st, const TrainConfig& c, int64_t& streak);

// Multi-map helpers (header comment). Paths in list files resolve against the list file's
// directory when the entry exists there, else like `map` (map_file) / resolve_path.
std::string list_entry_path(const std::string& entry, const std::string& list_file,
                            const std::string& root, bool is_map);
// The training maps of a maps_file, resolved, in file order.
std::vector<std::string> load_map_list(const std::string& path, const std::string& root);

struct OpponentWeight {
    std::string spec;
    double weight = 1.0;
};
// "spec:weight,..." (weight = last ':' field). Throws std::invalid_argument.
std::vector<OpponentWeight> parse_opponent_mix(const std::string& text);

// Opponent curriculum (opponent_schedule): segment `start` (first joint step) and its mix.
struct OpponentSegment {
    int64_t start = 0;
    std::string mix_text; // the segment's mix as written, whitespace removed
    std::vector<OpponentWeight> mix;
};
// "<start>=<mix>;<start>=<mix>..." (first start 0, strictly increasing starts, each mix as
// parse_opponent_mix). Throws std::invalid_argument.
std::vector<OpponentSegment> parse_opponent_schedule(const std::string& text);
// Index of the segment in force at 0-based joint step j: the last segment with start <= j.
int schedule_segment(const std::vector<OpponentSegment>& schedule, int64_t joint_step);

// Episode draws of multi-map training.
int draw_train_map(uint64_t seed, uint64_t episode, int num_maps);
int draw_train_opponent(uint64_t seed, uint64_t episode, const std::vector<OpponentWeight>& mix);

struct ValSetLine {
    std::string map, starts, opponent; // map and starts resolved
};
std::vector<ValSetLine> load_val_set(const std::string& path, const std::string& root);

struct ValRow {
    int64_t joint_step = 0, updates = 0;
    double epsilon = 0.0;
    int episodes = 0;
    double capture_rate = 0.0, rmst = 0.0, median_T = -1.0, cycle_frac = 0.0;
    std::string snapshot;
    // Per validation line (val_set; one entry for val_file).
    std::vector<double> line_capture, line_rmst;
};

struct TrainResult {
    std::string status = "OK"; // "OK" or "FAILED_divergence"
    std::string failure;       // details of a failure
    int64_t joint_steps = 0, episodes = 0, updates = 0, captures = 0;
    double wall_seconds = 0.0, update_seconds = 0.0, val_seconds = 0.0;
    double batch_seconds = 0.0;    // replay sampling and batch encoding (part of update_seconds)
    double act_seconds = 0.0;      // Learner::act during training
    double steps_per_second = 0.0; // joint steps / (loop time - validation - P5 table builds)
    // Joint steps after the warm-up per second of the loop after the warm-up (0 if none).
    double update_phase_steps_per_second = 0.0;
    int resumes = 0; // starts of this run that continued from a checkpoint
    std::vector<ValRow> val;
    // Per training map / opponent entry (index order of maps_file / opponent_mix; with
    // opponent_schedule the distinct specs of all segments in order of first appearance).
    std::vector<int64_t> map_episodes, map_captures, opp_episodes;
    // opponent_schedule only: finished episodes and captures per segment and mix entry
    // ([segment][entry], entry = index in that segment's mix); empty otherwise.
    std::vector<std::vector<int64_t>> segment_episodes, segment_captures;
};

// Test hooks (tests/test_rl_multimap.cpp). on_episode runs when episode `episode` begins, after
// its draws: training map index, opponent index, start state. on_batch runs on every replay batch
// before the update, with the maze list the batch was encoded with (index = ReplayEntry::map).
// on_episode_segment runs just before on_episode: the 0-based joint step at which the episode
// begins and its opponent_schedule segment (-1 without a schedule).
struct TrainHooks {
    std::function<void(int64_t episode, int map, int opponent, const State& start)> on_episode;
    std::function<void(int64_t episode, int64_t start_step, int segment)> on_episode_segment;
    std::function<void(const Replay& replay, const std::vector<int64_t>& idx,
                       const JointBatch& batch, const std::vector<const Maze*>& mazes)>
        on_batch;
};

// The run outputs (snap_*.pt, run.txt, val.csv, val_detail.csv, train_log.csv,
// FAILED_divergence) present in dir, sorted; other files are ignored.
std::vector<std::string> run_outputs_in(const std::string& dir);

// Runs one training run. root: repository root for relative paths. Writes the outputs listed
// above; log lines go to stderr when verbose. If out_dir already holds run outputs
// (run_outputs_in), throws std::runtime_error unless overwrite, which deletes them first.
TrainResult train(const TrainConfig& cfg, const std::string& root, bool verbose = true,
                  bool overwrite = false, const TrainHooks* hooks = nullptr);

} // namespace pm
