// Exact finite-horizon computations for k = 2 over ordered states (p, g0, g1)
// (ARCHITECTURE.md "Exact module"), ported from
// experiments/2026-11-08_feasibility/stage0/stage0.cpp (modes eval and ropt). State index (p * n +
// g0) * n + g1. All loops are OpenMP-parallel over p; every value is computed by one thread in a
// fixed order and every aggregate is summed per p and then over p in order, so results do not
// depend on the thread count.
//
// Terminal states (p == g0 or p == g1) are never reached from a non-terminal state (capture is
// detected on the transition). They hold value 1 (already captured) in every table.
#pragma once

#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/startset.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace pm {

// A memoryless scripted Pac-Man policy as an exact distribution over the Dir options:
//   P(o) = (1 - eta) / |support| * [o in support] + eta / |legal| for every legal option o.
// This covers P1 (support = legal), P2, P3, P5 (eta = 0) and P5-eta. `support` must be
// thread-safe and return a non-empty subset of pac_legal(s.pac).
struct PacmanModel {
    std::string name;
    std::function<uint8_t(const State&)> support;
    double eta = 0.0;
};

// A memoryless stochastic ghost team: `base` returns the joint-action distribution (joint index
// a0 + 4 * a1, as in pm_sim team_distribution); with eps > 0 each ghost independently replaces
// its action by a uniform legal move with probability eps (EpsilonTeam). `base` must be
// thread-safe; it is called once per non-terminal state.
struct GhostModel {
    std::string name;
    std::function<std::vector<JointProb>(const State&)> base;
    double eps = 0.0;
};

// "G0".."G5" or "G<i>:<eps>" via pm_sim team_distribution. The maze must outlive the model.
GhostModel make_ghost_model(const std::string& spec, const Maze& m);

struct ExactOptions {
    int H = 100;                      // horizon (number of backups)
    int threads = 0;                  // <= 0: OpenMP default
    const StartSet* starts = nullptr; // optional start set (k = 2) for per-start values
};

// Per-horizon aggregates of a value table V_h, h = 0..H.
struct ValueCurves {
    int H = 0;
    long long prot_count = 0;       // valid ordered protocol-R tuples
    std::vector<double> prot_mean;  // [h] uniform mean over valid ordered tuples
    std::vector<double> prot_min;   // [h]
    std::vector<double> prot_max;   // [h]
    std::vector<double> start_mean; // [h] mean over the start set (empty without one)
    std::vector<std::vector<double>> start_values; // [h][start i]
    std::vector<double> default_value; // [h] at the maze's default start (empty if none)

    // For values V_t = P(capture within t) of a stationary policy:
    // RMST_h = E[min(T, h)] = sum_{t=0}^{h-1} (1 - curve[t]).
    static double rmst(const std::vector<double>& curve, int h);
};

// Exact policy evaluation: V_h(s) = P(capture within h) when Pac-Man follows `pac` and the
// ghosts follow `ghosts`, for h = 0..H (stage0 mode eval).
ValueCurves evaluate_policy(const Maze& m, const PacmanModel& pac, const GhostModel& ghosts,
                            const ExactOptions& opt);

// R-opt(P): the ghost team that knows Pac-Man's distribution and maximises P(capture within h),
// computed in survival form E_h = 1 - V_h as in stage0 mode ropt.
struct RoptResult {
    ValueCurves value;                           // V_h = 1 - E_h
    std::vector<double> surv_prot_mean;          // [h] protocol-R mean of E_h (ordered)
    std::vector<double> surv_start_mean;         // [h] mean of E_h over the start set
    std::vector<double> frac_surv_gt0_unordered; // [h] fraction of valid tuples with a <= b and
                                                 // E_h > 0 (the research column)
};
RoptResult solve_ropt(const Maze& m, const PacmanModel& pac, const ExactOptions& opt);

// Discounted optimum against a known Pac-Man distribution: maximise E[gamma^(T-1) 1{T <= h}]
// by backward induction over (p, g0, g1, h):
//   Q_h(s, j) = sum_o P(o) [capture ? 1 : gamma * V_{h-1}(s')],   V_h(s) = max_j Q_h(s, j),
// with the optimal set mask_h(s) = { legal j : Q_h(s, j) >= V_h(s) - tol } as a 16-bit mask over
// joint index j = a0 + 4 * a1. The optimal policy evaluated here plays uniformly over mask_h(s)
// with h steps left: C_h(s) is its P(capture within h) and M_h(s) its E[min(T, h)].
struct DiscOptions {
    double gamma = 0.99;
    double tol = 1e-9;
    std::string out_path;     // binary output (see write format below); empty: not written
    std::vector<int> store_h; // horizons written to out_path; empty = all 1..H
    std::string pacman_spec;  // recorded in the header
    std::string p5_hash;      // recorded in the header ("-" if none)
};
struct DiscResult {
    ValueCurves value;       // V_h
    ValueCurves capture;     // C_h
    ValueCurves mean_min_T;  // M_h
    std::string file_sha256; // hash written to the file (empty if not written)
};
DiscResult solve_discounted(const Maze& m, const PacmanModel& pac, const ExactOptions& opt,
                            const DiscOptions& dopt);

// Discounted-optimum file ("pm-disc v1"):
//   text header: "pm-disc v1\n", then "key value\n" lines (map, map_sha256, n, k, H, gamma, tol,
//   pacman, p5_hash, layout, joint_index, value_type, mask_type, stored_h, block_bytes), then
//   "end_header\n";
//   then one block per stored h in increasing order: int32 h, double V[n^3], uint16 mask[n^3]
//   (little-endian, state index (p * n + g0) * n + g1);
//   then the footer "sha256 <hex>\n", the SHA-256 of every byte before the footer.
class DiscFile {
public:
    // Reads and parses the header; throws std::runtime_error on a malformed file.
    explicit DiscFile(const std::string& path);
    const std::string& header(const std::string& key) const; // throws if absent
    int n() const { return n_; }
    int H() const { return H_; }
    const std::vector<int>& stored_h() const { return stored_h_; }
    // Reads the block of horizon h (must be stored). Either output may be null.
    void read(int h, std::vector<double>* value, std::vector<uint16_t>* mask) const;
    // Recomputes the SHA-256 and compares it with the footer.
    bool verify() const;
    const std::string& footer_sha256() const { return footer_sha256_; }

private:
    std::string path_;
    std::vector<std::pair<std::string, std::string>> kv_;
    int n_ = 0, H_ = 0;
    std::vector<int> stored_h_;
    size_t header_bytes_ = 0, block_bytes_ = 0;
    std::string footer_sha256_;
};

} // namespace pm
