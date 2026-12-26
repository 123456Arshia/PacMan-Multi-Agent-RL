// Opponent factory: scripted Pac-Man policies by spec, and their exact distributions for the
// exact solvers.
//
// Specs: "P1", "P2", "P3" (delegated to pm_sim), "P5", "P5eta:<eta>" (k = 2; uses the order-(b)
// table, built and checked against <golden_dir>/p5_<map>.txt).
#pragma once

#include "exact.hpp"
#include "forced_table.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"

#include <memory>
#include <string>

namespace pm {

struct PacmanSpec {
    std::string base; // "P1", "P2", "P3" or "P5"
    double eta = 0.0; // only for P5
    bool needs_table() const { return base == "P5"; }
};

// Throws std::invalid_argument for an unknown spec.
PacmanSpec parse_pacman_spec(const std::string& spec);

// Builds the P5 table when the spec needs it (load_or_build_forced_table with
// write_golden_if_missing = false, so a missing golden file throws).
std::unique_ptr<PacmanPolicy> make_pacman(const std::string& spec, const Maze& m,
                                          const std::string& golden_dir);
// As above with an already loaded table (may be null for P1-P3).
std::unique_ptr<PacmanPolicy> make_pacman(const std::string& spec, const Maze& m,
                                          std::shared_ptr<const ForcedTable> table);

// Exact distribution of a spec for the exact solvers (support mask plus eta mixture).
// `table` must be non-null for P5 specs; the returned model keeps it alive.
PacmanModel make_pacman_model(const std::string& spec, const Maze& m,
                              std::shared_ptr<const ForcedTable> table);

} // namespace pm
