// Closed-form start values for a network initialised from a supervised policy
// (results/rlinit/PROTOCOL.md, section "Initialisation"; trainer key calibrate=1).
//
// The learner must be one shared network (arm shared or vdn) with the max combine:
//   Q_i(o, a) = V(o) + beta * (A(o, a) - max over legal a' of A(o, a'))
// Its advantage head holds the action logits of the supervised policy, so its greedy policy is
// that policy for every V and every beta > 0. Calibration chooses V and beta, without any
// gradient step and without changing the policy, so that the team value Q_tot = sum_i Q_i fits
// the real returns of the data in the replay buffer:
//
//   1. Episodes. The stored entries are walked in the order they were pushed. An episode is the
//      run of entries up to and including an entry with done; entries after the last done (an
//      unfinished episode) are not used.
//   2. Return of every entry of a finished episode: G_j = sum_{i >= j} gamma^(i-j) r_i (the
//      true team reward). That is gamma^tau if the capture comes tau steps later, 0 on timeout.
//   3. Regressors of an entry (double): x = [ sum_i f(o_i) (fc values), k, sum_i Delta_i ] with
//      f the features after the FC layer and Delta_i = A(o_i, a_i) - max_legal A(o_i, .) <= 0
//      for the action the ghost took. Model: G ~ w . sum_i f(o_i) + k b + beta sum_i Delta_i.
//   4. Ridge least squares on the fit episodes (episode number % 5 != 4; the others are held
//      out): normal equations in double, ridge = ridge_rel * (mean diagonal of the w block) on
//      w only, Cholesky.
//   5. beta = clamp(beta_ls, 0.005 / g, 0.05 / g) with g = the median, over the rows with at
//      least two legal actions, of the gap between the two largest legal advantages. If Q_tot
//      of some entry then lies outside [-0.5, 1.5], beta = 0.005 / g (the floor).
//      With beta_floor (trainer key calib_beta=floor) beta = 0.005 / g by rule, without the
//      clamp, and w, b are the ridge least-squares solution with beta fixed at that value
//      (beta_ls is still solved for and reported). This keeps the noisy least-squares beta out
//      of the start state, so runs with other warm-up seeds start with the same rule.
//   6. value.weight = w, value.bias = b, adv_scale = beta, in the online and target network.
#pragma once

#include "learner.hpp"
#include "replay.hpp"
#include "sim/maze.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace pm {

struct CalibReport {
    int64_t rows = 0, episodes = 0;         // entries and finished episodes used
    int64_t fit_rows = 0, heldout_rows = 0; // split by episode number
    int64_t captured_episodes = 0;
    double mean_G = 0.0;
    double beta_ls = 0.0, beta = 0.0; // least-squares value; value used
    bool clamped_lo = false, clamped_hi = false, floor_forced = false;
    bool beta_rule_floor = false; // beta fixed at 0.005 / g by rule (calib_beta=floor)
    double gap_median = 0.0; // g
    double bias = 0.0;
    double ridge = 0.0;
    // Explained variance 1 - SSE / SST of G: with the least-squares solution, and with the
    // values written to the network (float32 value head, the clamped beta).
    double r2_fit_ls = 0.0, r2_heldout_ls = 0.0, r2_fit_used = 0.0, r2_heldout_used = 0.0;
    double qtot_min = 0.0, qtot_max = 0.0, qtot_mean = 0.0; // with the values used
    double mean_delta = 0.0; // mean of sum_i Delta_i
    std::string text() const; // key=value lines (calib.txt)
};

// Monte Carlo return of every stored entry in push order (index 0 = the oldest stored entry);
// episode[j] = the number of the finished episode entry j belongs to (0, 1, ...), -1 for the
// entries of an unfinished last episode (their return is 0 and must not be used).
struct ReplayReturns {
    std::vector<int64_t> index;   // storage index of each entry, in push order
    std::vector<double> G;
    std::vector<int64_t> episode;
    int64_t episodes = 0;
};
ReplayReturns replay_returns(const Replay& replay, double gamma);

// Solves (A + diag) x = b for a symmetric positive definite n x n matrix (row-major, double) by
// Cholesky. Throws std::runtime_error if the matrix is not positive definite.
std::vector<double> cholesky_solve(std::vector<double> a, std::vector<double> b, int n);

// Calibrates and writes the value head and adv_scale (header comment). mazes: index =
// ReplayEntry::map. Throws std::runtime_error if the learner is not a one-network max-combine
// learner or the buffer holds fewer than 20 finished episodes.
CalibReport calibrate_value_head(Learner& learner, const std::vector<const Maze*>& mazes,
                                 const Replay& replay, int H, double gamma,
                                 double ridge_rel = 1e-3, bool beta_floor = false);

} // namespace pm
