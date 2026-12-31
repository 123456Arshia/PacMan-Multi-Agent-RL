// pm_ptable: build or verify the P5 order-(b) forced-time table and its golden file.
//
//   pm_ptable --map loops_a[,vendored,...] (--build | --verify) [--threads N]
//             [--golden-dir DIR] [--force]
//
// --build   builds the table; writes <golden-dir>/p5_<map>.txt if it is missing (or with
//           --force), otherwise checks it.
// --verify  builds the table and checks it against the golden file (missing file = error).
// Tables are never written to disk (plan 5.2); only the golden values are.
#include "exact/forced_table.hpp"
#include "sim/maze.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <sstream>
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
    std::fprintf(stderr, "usage: pm_ptable --map M[,M2...] (--build | --verify) [--threads N] "
                         "[--golden-dir DIR] [--force]\n");
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    std::string maps, mode, golden_dir = std::string(PM_SOURCE_DIR) + "/configs";
    int threads = 0;
    bool force = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--map")
                maps = next();
            else if (a == "--build")
                mode = "build";
            else if (a == "--verify")
                mode = "verify";
            else if (a == "--threads")
                threads = std::stoi(next());
            else if (a == "--golden-dir")
                golden_dir = next();
            else if (a == "--force")
                force = true;
            else
                return usage();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "pm_ptable: %s\n", e.what());
            return usage();
        }
    }
    if (maps.empty() || mode.empty()) return usage();
    int rc = 0;
    for (const std::string& name : split(maps, ',')) {
        try {
            const pm::Maze m = pm::Maze::load(map_path(name));
            const std::string golden = pm::forced_table_golden_path(golden_dir, m);
            const pm::ForcedTable t = pm::ForcedTable::build(m, threads);
            const auto& s = t.stats();
            std::printf("%s n=%d sweeps=%d build=%.2fs valid=%lld forced=%lld mean=%.3f median=%d "
                        "p90=%d max=%d hash=%s\n",
                        m.name().c_str(), m.n(), t.sweeps(), t.build_seconds(), s.valid_ordered,
                        s.forced, s.mean_T, s.median_T, s.p90_T, s.max_T, t.hash().c_str());
            const bool exists = std::filesystem::exists(golden);
            if (mode == "build" && (!exists || force)) {
                std::ofstream f(golden, std::ios::binary | std::ios::trunc);
                f << pm::forced_table_golden_text(m, t);
                if (!f) throw std::runtime_error("cannot write " + golden);
                std::printf("  wrote %s\n", golden.c_str());
                continue;
            }
            if (!exists) throw std::runtime_error("golden file missing: " + golden);
            const std::string err = pm::check_forced_table_golden(m, t, golden);
            if (!err.empty()) {
                std::printf("  MISMATCH %s: %s\n", golden.c_str(), err.c_str());
                rc = 1;
            } else {
                std::printf("  OK %s\n", golden.c_str());
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "pm_ptable: %s: %s\n", name.c_str(), e.what());
            rc = 1;
        }
    }
    return rc;
}
