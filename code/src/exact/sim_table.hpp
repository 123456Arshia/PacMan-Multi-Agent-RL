// Guaranteed-capture-time tables of the SIMULTANEOUS game for k = 2 (results/imit/PROTOCOL.md,
// section "Oracle").
//
// ForcedTable W (forced_table.hpp) is the forced time when Pac-Man commits first each step and the
// ghosts see his move. In the real game the moves are simultaneous, so W is not a guarantee for a
// ghost team that cannot see the move. SimTable is the guarantee that needs no such information:
//
//   T(s) = 0                                                            if s is terminal (p == a or p == b)
//   T(s) = 1 + min over legal joint ghost actions a_G
//                max over evader options a_P in O(s) of  T(F(s, a_G, a_P))
//
// F is the simulator's transition (pm::step): all moves at once, then capture by same cell or
// swap; a capturing branch counts T = 0. T(s) = kNotForced if no joint action has all its branches
// forced. Two option sets O(s) (EvaderSet):
//
//   All  O(s) = every legal Pac-Man option (STAY included): the guarantee against ANY evader,
//        randomised or not, whatever it knows.
//   P5   O(s) = the support of the benchmark evader P5 at s, read from p5_support() itself
//        (p5_support_table): the guarantee against P5 only. An evader that plays outside the
//        support is not covered.
//
// Facts (tested in tests/test_exact_simtable.cpp): T_all >= T_p5 >= W pointwise (kNotForced
// counting as infinity); the table is symmetric in (a, b).
//
// Built by synchronous (Jacobi) sweeps like ForcedTable: sweep t sets T = t on every unset
// non-terminal state that has a joint action whose every branch captures or reaches a state set in
// an earlier sweep. A sweep never reads an entry set in the same sweep, so the table does not
// depend on the schedule or the thread count. A state can only become set in sweep t if one of its
// successors was set in sweep t - 1; rows (p, a, *) none of whose successor rows changed are
// skipped (an exact pruning, not an approximation).
//
// Optimal joint actions: A*(s) = { a_G legal : max_{a_P in O(s)} T(F(s, a_G, a_P)) = T(s) - 1 }
// (sim_joint_eval). Joint index j = a0 + 4 * a1.
#pragma once

#include "forced_table.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pm {

inline constexpr const char* kSimTableSolver = "simgame-v1";

enum class EvaderSet : int { All = 0, P5 = 1 };
// "all" / "p5".
const char* evader_set_name(EvaderSet e);
EvaderSet parse_evader_set(const std::string& s);

// P5's support (5-bit Dir mask) for every ordered state, index (p * n + a) * n + b, computed by
// calling p5_support() on each state (terminal states hold pac_legal: never read by the solver).
std::vector<uint8_t> p5_support_table(const Maze& m, const ForcedTable& w, int threads = 0);

class SimTable {
public:
    static constexpr uint16_t kTerminal = 0;
    static constexpr uint16_t kNotForced = UINT16_MAX;

    int n() const { return n_; }
    size_t index(int p, int a, int b) const {
        return (static_cast<size_t>(p) * n_ + a) * static_cast<size_t>(n_) + b;
    }
    uint16_t at(int p, int a, int b) const { return t_[index(p, a, b)]; }
    uint16_t at(const State& s) const { return at(s.pac, s.ghost[0], s.ghost[1]); }
    const std::vector<uint16_t>& data() const { return t_; }
    EvaderSet evader() const { return evader_; }
    int sweeps() const { return sweeps_; }
    double build_seconds() const { return build_seconds_; }
    const std::string& map_name() const { return map_name_; }
    const std::string& map_sha256() const { return map_sha256_; }

    // `support`: the option masks (p5_support_table) for EvaderSet::P5; must be null for All
    // (every legal option). threads <= 0: the OpenMP default.
    static SimTable build(const Maze& m, EvaderSet evader, const std::vector<uint8_t>* support,
                          int threads = 0);

    // Binary cache file: a text header line
    //   "pm-simtable-v1 <solver> <evader> <map name> <map sha256> <n> <sweeps>\n"
    // followed by n^3 uint16 little-endian values. load() throws std::runtime_error if the header
    // does not match the maze / evader / solver or the file is truncated.
    void save(const std::string& path) const;
    static SimTable load(const std::string& path, const Maze& m, EvaderSet evader);

private:
    int n_ = 0;
    EvaderSet evader_ = EvaderSet::All;
    std::vector<uint16_t> t_;
    int sweeps_ = 0;
    double build_seconds_ = 0.0;
    std::string map_name_, map_sha256_;
};

// "<cache_dir>/<map name>.<map sha256, 12 hex>.<evader>.simtable"
std::string sim_table_cache_path(const std::string& cache_dir, const Maze& m, EvaderSet evader);

// Loads the cached table or builds and caches it (cache_dir is created). For EvaderSet::P5 a
// build needs `w` (the order-(b) table of the same map); it may be null when the cache exists.
// *built is set to whether the table was built now.
SimTable load_or_build_sim_table(const Maze& m, EvaderSet evader, const std::string& cache_dir,
                                 const ForcedTable* w, int threads = 0, bool* built = nullptr);

// The evader's option mask at s: pac_legal for All, p5_support(m, *w, s) for P5 (w required).
uint8_t evader_options(const Maze& m, EvaderSet evader, const ForcedTable* w, const State& s);

inline constexpr int kSimInf = 1 << 20;

// One-step look-ahead of every joint ghost action at a non-terminal state.
struct JointEval {
    int T = 0;                    // T(s), kSimInf if not forced
    uint16_t legal = 0;           // joint actions legal for both ghosts (bit j = a0 + 4 a1)
    uint16_t optimal = 0;         // A*(s): empty iff T(s) is not forced
    // worst[j] = max over options of (0 if the branch captures, else T(next)); kSimInf if some
    // branch is not forced; -1 for an illegal joint action. T(s) = 1 + min over legal j.
    std::array<int, 16> worst{};
    // Regret of joint action j in steps: worst[j] - (T(s) - 1), kSimInf if worst is; only
    // meaningful when T(s) is forced.
    int regret(int j) const { return worst[j] >= kSimInf ? kSimInf : worst[j] - (T - 1); }
};
// `options`: the evader's option mask at s (evader_options). s must be non-terminal with k = 2.
JointEval sim_joint_eval(const Maze& m, const SimTable& t, const State& s, uint8_t options);

// Per-map statistics for the oracle report. "prot" = over all valid ordered protocol-R tuples
// (every ghost at BFS distance >= 8 from Pac-Man; protocol R is uniform over them, so these are
// exact probabilities, not estimates). "all" = over all ordered non-terminal states.
struct SimTableStats {
    long long prot = 0, prot_forced = 0, prot_le90 = 0;
    long long all = 0, all_forced = 0;
    double prot_mean_T = 0.0; // over the forced ones
    int prot_max_T = 0, all_max_T = 0;
    double all_mean_optimal = 0.0; // mean |A*| over forced non-terminal states
    double prot_mean_optimal = 0.0;
    double all_mean_legal = 0.0; // mean number of legal joint actions over the same states
};
// `support` as in SimTable::build.
SimTableStats sim_table_stats(const Maze& m, const SimTable& t, const std::vector<uint8_t>* support,
                              int threads = 0);

// Pointwise comparison of two tables of one map (kNotForced = infinity), over protocol-R tuples
// and over all non-terminal states: how often lo is forced, hi is forced, both equal (among the
// states where lo is forced), the mean of hi - lo where both are forced, and the number of
// violations of lo <= hi (must be 0 for (W, T_p5) and (T_p5, T_all)).
struct TableCompare {
    long long prot = 0, prot_lo_forced = 0, prot_hi_forced = 0, prot_equal = 0;
    long long all = 0, all_lo_forced = 0, all_hi_forced = 0, all_equal = 0;
    double prot_mean_gap = 0.0, all_mean_gap = 0.0;
    int prot_max_gap = 0, all_max_gap = 0;
    long long violations = 0;
};
TableCompare compare_tables(const Maze& m, const std::vector<uint16_t>& lo,
                            const std::vector<uint16_t>& hi);

} // namespace pm
