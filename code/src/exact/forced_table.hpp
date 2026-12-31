// Order-(b) forced-capture-time table for k = 2 (ARCHITECTURE.md "Exact module", plan 5.2).
//
// W(p, a, b) is the number of joint steps within which two ghosts at a and b force capture of
// Pac-Man at p when Pac-Man commits first each step (the ghosts see his move): 0 for terminal
// states (p == a or p == b), kNotForced if the ghosts cannot force capture. Built by synchronous
// (Jacobi) sweeps, ported from experiments/2026-11-08_feasibility/stage0/stage0.cpp
// compute_win_b: sweep t sets W = t on every unset non-terminal state where, for every Pac-Man
// option o, some joint ghost reply captures (same cell or swap) or leads to a state set in an
// earlier sweep (W < t). Sweep t never reads an entry set in sweep t, so the table does not depend
// on the schedule or the thread count.
#pragma once

#include "sim/maze.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pm {

inline constexpr const char* kForcedTableSolver = "orderb-v1";

// Protocol-R statistics of the forced time over valid ordered tuples (p, a, b) with
// dist(p, a) >= 8 and dist(p, b) >= 8 (stage0 Table D, rgame_b_k2.csv).
struct ForcedTableStats {
    long long valid_ordered = 0; // number of valid ordered tuples
    long long forced = 0;        // ... of which forced
    double mean_T = 0.0;         // mean forced time over the forced ones
    int median_T = 0;            // smallest t with cumulative count >= ceil(0.5 * forced)
    int p90_T = 0;               // same with 0.9
    int max_T = 0;
};

class ForcedTable {
public:
    static constexpr uint16_t kTerminal = 0;
    static constexpr uint16_t kNotForced = UINT16_MAX;

    int n() const { return n_; }
    size_t index(int p, int a, int b) const {
        return (static_cast<size_t>(p) * n_ + a) * static_cast<size_t>(n_) + b;
    }
    // Full n^3 table, symmetric in (a, b).
    uint16_t at(int p, int a, int b) const { return w_[index(p, a, b)]; }
    const std::vector<uint16_t>& data() const { return w_; }

    // Number of sweeps that set at least one entry (= the largest finite forced time).
    int sweeps() const { return sweeps_; }
    double build_seconds() const { return build_seconds_; }
    // Canonical SHA-256 (hex): header "<map sha256>|<n>|orderb-v1", then W(p, a, b) as uint16
    // little-endian for p in 0..n-1, a in 0..n-1, b in a..n-1.
    const std::string& hash() const { return hash_; }
    const std::string& map_name() const { return map_name_; }
    const std::string& map_sha256() const { return map_sha256_; }
    const ForcedTableStats& stats() const { return stats_; }

    // threads <= 0: the OpenMP default.
    static ForcedTable build(const Maze& m, int threads = 0);

private:
    int n_ = 0;
    std::vector<uint16_t> w_;
    int sweeps_ = 0;
    double build_seconds_ = 0.0;
    std::string hash_, map_name_, map_sha256_;
    ForcedTableStats stats_;
};

// The canonical hash of a full table (see ForcedTable::hash()).
std::string forced_table_hash(const std::string& map_sha256, int n, const std::vector<uint16_t>& w);
ForcedTableStats forced_table_stats(const Maze& m, const std::vector<uint16_t>& w);

// Golden file text (key=value lines, '#' comments) for a built table.
std::string forced_table_golden_text(const Maze& m, const ForcedTable& t);
// Compares a built table with the golden file at `path`. Returns an empty string if every key
// matches, otherwise a description of the first mismatch. Throws if the file cannot be read.
std::string check_forced_table_golden(const Maze& m, const ForcedTable& t, const std::string& path);

// "<golden_dir>/p5_<map name>.txt"
std::string forced_table_golden_path(const std::string& golden_dir, const Maze& m);

// Builds the table (tables are never stored) and checks it against the golden file. If the file
// is missing it is written when write_golden_if_missing is true, otherwise std::runtime_error is
// thrown. A mismatch always throws std::runtime_error.
std::shared_ptr<const ForcedTable> load_or_build_forced_table(const Maze& m,
                                                              const std::string& golden_path,
                                                              bool write_golden_if_missing,
                                                              int threads = 0);

} // namespace pm
