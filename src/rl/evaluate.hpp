// Evaluator (ARCHITECTURE.md "Evaluator", EXPERIMENT_PLAN 6.5, 6.6).
//
// One episode per start of a start-set file, learning disabled. Randomness: a single stream per
// episode, Stream(stream_key("eval-ties", seed, start_id)), shared by Pac-Man (ties, P5-eta's
// perturbation) and the ghost team (heuristic ties, evaluation-epsilon draws), drawn in step
// order: in every step Pac-Man acts first, then the ghost team. This is exactly the order of
// pm_baselines, so a heuristic evaluated here reproduces pm_baselines episode for episode, and
// policies whose trajectories coincide see the same random numbers.
//
// Ghost policies (make_eval_policy):
//   heuristic:G<i>        rule G0..G5 wrapped in EpsilonTeam with the evaluation eps
//   heuristic:G<i>:<eps>  as above with a fixed eps (the evaluation eps is ignored)
//   snapshot:PATH         a learner snapshot (arm, k and the observation setting from the
//                          snapshot meta data: a 6-plane snapshot, as written before the distance
//                          plane existed, or a 7-plane one written with obs_dist_plane=1; either
//                          allocentric or egocentric, obs_egocentric=1)
//   untrained:<arm>[:<seed>][:dist][:ego] a freshly initialised learner (same initialisation as
//                          training seed <seed>; seed 0 when omitted); 6 observation planes, or 7
//                          (the distance plane, obs_dist_plane=1) with ":dist"; the egocentric
//                          observation (obs_egocentric=1) with ":ego". The trailing flags combine
//                          in either order (each at most once); the policy's name lists them as
//                          untrained:<arm>:<seed>[:dist][:ego].
// Learned policies act through Learner::act (per ghost one uniform01() draw; below eps a uniform
// legal move, else the greedy legal action, ties to the lowest index).
//
// Per-episode measures (k >= 1; cooperation measures are 0 when they do not apply):
//   parity       one digit per ghost slot: the BFS distance from Pac-Man to that ghost at the
//                start, mod 2 (e.g. "01"), on bipartite maps (Maze::bipartite(): every bordered
//                map, where it equals the plain Manhattan distance mod 2; it is NOT the
//                wrap-aware Manhattan parity on borderless maps). On a non-bipartite map (a cycle
//                winds once around through horizontal wrap edges, 29 columns being odd) distance
//                parity is not an invariant of the position and every slot is written as '-'
//                (e.g. "--").
//   captured, T  T = capture step, or H on timeout
//   type         same|swap|none
//   cycle        1 if the episode timed out and some (pac, ghosts) configuration repeated
//                (hash set of positions per episode, t excluded)
//   interception 1 if captured and (a) the capturing ghost (lowest capturing slot) captured by a
//                swap or moved opposite to Pac-Man's last move, where the last move (from -> to)
//                is Pac-Man's most recent non-STAY move up to and including the capture step,
//                and (b) some teammate j was within 5 steps of Pac-Man and behind him in the
//                pre-capture state s_{T-1}: d(g_j, p) <= 5 and d(g_j, from) < d(g_j, to)
//   sandwich     1 if captured and in one of the last 5 pre-capture states s_{T-5..T-1} some pair
//                of ghosts (i, j) had d(g_i, p) + d(p, g_j) == d(g_i, g_j) with both d > 0
//   bunching     fraction of post-step states s_1..s_T with two or more ghosts on one cell
//                (as maps_tools/analyze.cpp; 0 for k = 1)
#pragma once

#include "learner.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"
#include "sim/startset.hpp"
#include "sim/trace.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace pm {

// A ghost team as seen by the evaluator and the trainer's validation.
struct EvalPolicy {
    virtual ~EvalPolicy() = default;
    // Writes legal actions for slots 0..s.k-1. `q`, if non-null, receives the values recorded in
    // traces (learned policies: Q[slot][a] for every slot, then Q_tot of the chosen joint action
    // for VDN; heuristics: nothing).
    virtual void act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
                     std::vector<float>* q) = 0;
    virtual std::string name() const = 0;
    // Checkpoint id for traces ("-" if none).
    virtual std::string checkpoint() const { return "-"; }
    // If >= 0 the policy uses this eps whatever the evaluation eps is.
    virtual double fixed_eps() const { return -1.0; }
};

// Heuristic team G0..G5 with epsilon perturbation (EpsilonTeam: draws for every eps, also 0).
class HeuristicEvalPolicy final : public EvalPolicy {
public:
    explicit HeuristicEvalPolicy(GhostRule rule, double fixed_eps = -1.0);
    void act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
             std::vector<float>* q) override;
    std::string name() const override;
    double fixed_eps() const override { return fixed_eps_; }

private:
    GhostRule rule_;
    double fixed_eps_;
    std::shared_ptr<GhostTeamPolicy> base_;
    std::unique_ptr<EpsilonTeam> team_;
    double team_eps_ = -1.0;
};

// A learner (not owned) acting through Learner::act.
class LearnedEvalPolicy final : public EvalPolicy {
public:
    LearnedEvalPolicy(Learner& learner, std::string name, std::string checkpoint);
    void act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
             std::vector<float>* q) override;
    std::string name() const override { return name_; }
    std::string checkpoint() const override { return checkpoint_; }

private:
    Learner& learner_;
    std::string name_, checkpoint_;
};

// A learned policy together with the learner it owns.
class OwningLearnedPolicy final : public EvalPolicy {
public:
    OwningLearnedPolicy(std::unique_ptr<Learner> learner, std::string name, std::string checkpoint)
        : learner_(std::move(learner)), inner_(*learner_, std::move(name), std::move(checkpoint)) {}
    void act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
             std::vector<float>* q) override {
        inner_.act(m, s, eps, stream, out, q);
    }
    std::string name() const override { return inner_.name(); }
    std::string checkpoint() const override { return inner_.checkpoint(); }
    Learner& learner() { return *learner_; }

private:
    std::unique_ptr<Learner> learner_;
    LearnedEvalPolicy inner_;
};

// Parses a policy spec (see the header comment). k and H configure learners (a snapshot's k must
// equal k). threads: torch threads for learners. Throws std::invalid_argument / runtime_error.
std::unique_ptr<EvalPolicy> make_eval_policy(const std::string& spec, int k, int H,
                                             int threads = 1);

struct EvalOptions {
    int H = 100;
    double eps = 0.0;
    uint64_t seed = 0; // eval-ties seed (identical for every policy)
    int limit = 0;     // > 0: only the first `limit` starts of the set
    // Traces: written to trace_dir/trace_<start id>.txt when trace_dir is non-empty, for the
    // start ids in trace_ids (all starts if empty).
    std::string trace_dir;
    std::vector<int> trace_ids;
    std::string run_id = "-";
    std::string p5_hash = "-";
};

struct EpisodeRecord {
    int start_id = -1;
    std::string parity;
    bool captured = false;
    int T = 0;
    CaptureType type = CaptureType::None;
    bool cycle = false;
    bool interception = false;
    bool sandwich = false;
    double bunching = 0.0;
};

struct EvalSummary {
    int episodes = 0, captures = 0, timeouts = 0, cycles = 0;
    int same_cell = 0, swap = 0, interceptions = 0, sandwiches = 0;
    double capture_rate = 0.0;
    double rmst = 0.0;      // mean of min(T, H)
    double median_T = -1.0; // among captures (mean of the middle two for an even count); -1 if none
    double cycle_frac = 0.0; // cycles / timeouts (0 if no timeouts)
    double bunching = 0.0;   // mean over episodes
};

struct EvalResult {
    std::vector<EpisodeRecord> episodes;
    EvalSummary summary;
};

// Cooperation measures and cycle flag of one finished episode. states = s_0..s_T, pac_actions and
// ghost_actions per step (size T).
struct EpisodeMeasures {
    bool cycle = false, interception = false, sandwich = false;
    double bunching = 0.0;
};
EpisodeMeasures episode_measures(const Maze& m, const std::vector<State>& states,
                                 const std::vector<int>& pac_actions,
                                 const std::vector<std::array<int, kMaxGhosts>>& ghost_actions,
                                 bool captured, CaptureType type);

std::string start_parity(const Maze& m, const State& s);

// Runs one episode from `start` (t is reset to 0). If `trace` is non-null it is filled
// completely (header, steps, footer).
EpisodeRecord run_eval_episode(const Maze& m, PacmanPolicy& pac, EvalPolicy& ghosts,
                               const State& start, int start_id, const EvalOptions& opt,
                               Trace* trace = nullptr);

// Every start of the set in file order (sequential).
EvalResult evaluate(const Maze& m, PacmanPolicy& pac, EvalPolicy& ghosts, const StartSet& starts,
                    const EvalOptions& opt);

EvalSummary summarize(const std::vector<EpisodeRecord>& eps, int H);

const char* capture_type_name(CaptureType t);
// "start_id,parity,captured,T,type,cycle,interception,sandwich,bunching"
const char* episode_csv_header();
std::string episode_csv_row(const EpisodeRecord& e);

} // namespace pm
