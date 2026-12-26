// pm_mapcheck: graph statistics and the k = 2 feasibility filter of a map (maps/e3/README.md).
//
//   pm_mapcheck --map M[,M2...] [--threads N] [--max-T 90] [--min-forced 0.999] [--out TSV]
//
// For each map: builds the order-(b) forced-time table (the table behind P5; never stored) and
// prints one tab-separated row with
//   n, edges, cycle_rank (= edges - n + 1, the number of independent loops), dead_ends,
//   junctions (degree >= 3), wrap_edges, diameter,
//   all_states / all_forced: non-terminal states (p, a, b) with p != a, p != b (ordered ghosts)
//                            and how many of them are forced (W finite),
//   prot_valid / prot_forced: protocol-R tuples (both ghosts at BFS distance >= 8) and forced ones,
//   mean_T, median_T, p90_T, max_T: the forced time over forced protocol-R tuples,
//   sweeps, build_s, table_mb, table_sha256,
//   pass: 1 if (every non-terminal state is forced or prot_forced / prot_valid >= --min-forced)
//         and max_T <= --max-T, i.e. an optimal two-ghost team captures P5 (the evader that
//         commits first and maximises the forced time) from every protocol-R start within
//         max_T <= H steps; reason: why a map failed.
// Exit code 0 when every map was processed (pass or fail), 1 on an error.
#include "exact/forced_table.hpp"
#include "sim/maze.hpp"

#include <cstdio>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef PM_SOURCE_DIR
#define PM_SOURCE_DIR "."
#endif

namespace {

std::string map_path(const std::string& map) {
    if (map.find('/') != std::string::npos || map.ends_with(".txt")) return map;
    return std::string(PM_SOURCE_DIR) + "/maps/" + map + ".txt";
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, sep))
        if (!tok.empty()) out.push_back(tok);
    return out;
}

int usage() {
    std::fprintf(stderr, "usage: pm_mapcheck --map M[,M2...] [--threads N] [--max-T 90] "
                         "[--min-forced 0.999] [--out TSV]\n");
    return 2;
}

const char* kHeader = "map\tfile\tn\tedges\tcycle_rank\tdead_ends\tjunctions\twrap_edges\tdiameter"
                      "\tall_states\tall_forced\tall_forced_frac\tprot_valid\tprot_forced"
                      "\tprot_forced_frac\tmean_T\tmedian_T\tp90_T\tmax_T\tsweeps\tbuild_s"
                      "\ttable_mb\ttable_sha256\tpass\treason\n";

} // namespace

int main(int argc, char** argv) {
    std::string maps, out_path;
    int threads = 0, max_T = 90;
    double min_forced = 0.999;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--map")
                maps = next();
            else if (a == "--threads")
                threads = std::stoi(next());
            else if (a == "--max-T")
                max_T = std::stoi(next());
            else if (a == "--min-forced")
                min_forced = std::stod(next());
            else if (a == "--out")
                out_path = next();
            else
                return usage();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "pm_mapcheck: %s\n", e.what());
            return usage();
        }
    }
    if (maps.empty()) return usage();
    FILE* out = stdout;
    if (!out_path.empty()) {
        out = std::fopen(out_path.c_str(), "w");
        if (!out) {
            std::fprintf(stderr, "pm_mapcheck: cannot write %s\n", out_path.c_str());
            return 1;
        }
    }
    std::fputs(kHeader, out);
    int rc = 0;
    for (const std::string& name : split(maps, ',')) {
        try {
            const std::string path = map_path(name);
            const pm::Maze m = pm::Maze::load(path);
            const int n = m.n();
            int junctions = 0;
            for (int c = 0; c < n; c++)
                junctions += m.degree(c) >= 3;
            const pm::ForcedTable t = pm::ForcedTable::build(m, threads);
            long long all_states = 0, all_forced = 0;
            for (int p = 0; p < n; p++)
                for (int a = 0; a < n; a++) {
                    if (a == p) continue;
                    for (int b = 0; b < n; b++) {
                        if (b == p) continue;
                        all_states++;
                        all_forced += t.at(p, a, b) != pm::ForcedTable::kNotForced;
                    }
                }
            const auto& s = t.stats();
            const double all_frac =
                all_states ? static_cast<double>(all_forced) / static_cast<double>(all_states)
                           : 0.0;
            const double prot_frac = s.valid_ordered ? static_cast<double>(s.forced) /
                                                           static_cast<double>(s.valid_ordered)
                                                     : 0.0;
            std::string reason;
            if (s.valid_ordered == 0)
                reason = "no protocol-R start";
            else if (all_forced != all_states && prot_frac < min_forced)
                reason = "forced fraction below threshold";
            if (s.max_T > max_T)
                reason +=
                    std::string(reason.empty() ? "" : "; ") + "max_T > " + std::to_string(max_T);
            const double table_mb = static_cast<double>(t.data().size()) * 2.0 / (1024.0 * 1024.0);
            std::fprintf(out,
                         "%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%lld\t%lld\t%.6f\t%lld\t%lld\t%.6f"
                         "\t%.3f\t%d\t%d\t%d\t%d\t%.2f\t%.1f\t%s\t%d\t%s\n",
                         m.name().c_str(), path.c_str(), n, m.num_edges(), m.num_edges() - n + 1,
                         m.num_dead_ends(), junctions, m.num_wrap_edges(), m.diameter(), all_states,
                         all_forced, all_frac, s.valid_ordered, s.forced, prot_frac, s.mean_T,
                         s.median_T, s.p90_T, s.max_T, t.sweeps(), t.build_seconds(), table_mb,
                         t.hash().c_str(), reason.empty() ? 1 : 0,
                         reason.empty() ? "-" : reason.c_str());
            std::fflush(out);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "pm_mapcheck: %s: %s\n", name.c_str(), e.what());
            rc = 1;
        }
    }
    if (out != stdout) std::fclose(out);
    return rc;
}
