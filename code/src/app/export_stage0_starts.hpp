// Exporter of the research protocol-R starts used by experiments/2026-11-08_feasibility/stage0.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace pm::stage0 {

// One start: Pac-Man (row, col), then (row, col) of ghosts 0..k-1.
using RcTuple = std::vector<int>;

// For seed = 0..count-1: the tuple drawn by the research sample_start(M, k, 0, rng, p, g) with
// rng = std::mt19937_64(seed), on the research map (cell ids in BFS order from 'p'). This is the
// only code under src/ that uses std::mt19937_64 and std::uniform_int_distribution: it reproduces
// the research code verbatim, so the frozen validation starts can be regenerated and checked.
std::vector<RcTuple> export_stage0_starts(const std::string& map_dir, const std::string& name,
                                          int k, int count);

} // namespace pm::stage0
