// pm_eval: evaluate a ghost policy on a start-set file (ARCHITECTURE.md "Evaluator";
// measures defined in src/rl/evaluate.hpp).
//
//   pm_eval --policy snapshot:PATH|heuristic:G<i>[:<eps>]|untrained:<arm>[:<seed>][:dist][:ego]
//           --map M --opp P --starts FILE --out CSV
//           [--eps 0[,0.1,...]] [--H 100] [--seed 0] [--limit N] [--traces DIR]
//           [--trace-ids 1,2,...] [--summary CSV] [--golden-dir DIR] [--threads 1]
//           [--run-id TEXT]
//
// One episode per start (and eps). Randomness: Stream(stream_key("eval-ties", seed, start_id)),
// shared by Pac-Man and the ghosts in step order (Pac-Man first), as in pm_baselines.
// --out: per-episode CSV (policy, eps, then the evaluate.hpp columns). The summary (capture rate,
// RMST, median T, cycles, cooperation counts) is printed and, with --summary, appended to a CSV
// (header written when the file is new). With several eps values, traces go to DIR/eps_<eps>/.
#include "exact/opponents.hpp"
#include "rl/evaluate.hpp"
#include "rl/trainer.hpp"
#include "sim/maze.hpp"
#include "sim/startset.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#ifndef PM_SOURCE_DIR
#define PM_SOURCE_DIR "."
#endif

namespace {

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, sep))
        if (!tok.empty()) out.push_back(tok);
    return out;
}

int usage() {
    std::fprintf(stderr,
                 "usage: pm_eval --policy SPEC --map M --opp P --starts FILE --out CSV\n"
                 "       [--eps LIST] [--H 100] [--seed 0] [--limit N] [--traces DIR]\n"
                 "       [--trace-ids LIST] [--summary CSV] [--golden-dir DIR] [--threads 1]\n"
                 "       [--run-id TEXT]\n"
                 "  SPEC: snapshot:PATH | heuristic:G<i>[:<eps>] | "
                 "untrained:<arm>[:<seed>][:dist][:ego]\n"
                 "  (snapshot: 6 or 7 observation planes, allocentric or egocentric, as\n"
                 "  recorded in the snapshot; :dist = an untrained network with the 7th,\n"
                 "  distance-to-Pac-Man plane; :ego = the egocentric observation)\n");
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    std::string policy, map, opp, starts_path, out_path, summary_path, traces, trace_ids,
        eps_list = "0", run_id = "-", golden_dir = std::string(PM_SOURCE_DIR) + "/configs";
    int H = 100, limit = 0, threads = 1;
    uint64_t seed = 0;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--policy")
                policy = next();
            else if (a == "--map")
                map = next();
            else if (a == "--opp")
                opp = next();
            else if (a == "--starts")
                starts_path = next();
            else if (a == "--out")
                out_path = next();
            else if (a == "--summary")
                summary_path = next();
            else if (a == "--eps")
                eps_list = next();
            else if (a == "--H")
                H = std::stoi(next());
            else if (a == "--seed")
                seed = std::stoull(next());
            else if (a == "--limit")
                limit = std::stoi(next());
            else if (a == "--traces")
                traces = next();
            else if (a == "--trace-ids")
                trace_ids = next();
            else if (a == "--golden-dir")
                golden_dir = next();
            else if (a == "--threads")
                threads = std::stoi(next());
            else if (a == "--run-id")
                run_id = next();
            else
                return usage();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "pm_eval: %s\n", e.what());
            return usage();
        }
    }
    if (policy.empty() || map.empty() || opp.empty() || starts_path.empty() || out_path.empty())
        return usage();
    try {
        const pm::Maze m = pm::Maze::load(pm::map_file(map, PM_SOURCE_DIR));
        const pm::StartSet starts =
            pm::StartSet::load(pm::resolve_path(starts_path, PM_SOURCE_DIR), m);
        const pm::PacmanSpec ps = pm::parse_pacman_spec(opp);
        std::shared_ptr<const pm::ForcedTable> table;
        if (ps.needs_table())
            table = pm::load_or_build_forced_table(
                m, pm::forced_table_golden_path(pm::resolve_path(golden_dir, PM_SOURCE_DIR), m),
                false, threads);
        auto pac = pm::make_pacman(opp, m, table);
        auto ghosts = pm::make_eval_policy(policy, starts.k, H, threads);

        std::vector<double> eps_values;
        for (const auto& e : split(eps_list, ',')) {
            const double v = std::stod(e);
            if (!(v >= 0.0 && v <= 1.0)) throw std::runtime_error("eps outside [0,1]: " + e);
            eps_values.push_back(v);
        }
        if (ghosts->fixed_eps() >= 0.0) {
            if (eps_list != "0" && (eps_values.size() != 1 || eps_values[0] != ghosts->fixed_eps()))
                throw std::runtime_error("the policy spec fixes eps; do not pass --eps");
            eps_values = {ghosts->fixed_eps()};
        }

        FILE* out = std::fopen(out_path.c_str(), "w");
        if (!out) throw std::runtime_error("cannot write " + out_path);
        std::fprintf(out, "policy,eps,%s\n", pm::episode_csv_header());
        FILE* sum = nullptr;
        if (!summary_path.empty()) {
            const bool fresh = !std::filesystem::exists(summary_path);
            sum = std::fopen(summary_path.c_str(), "a");
            if (!sum) throw std::runtime_error("cannot write " + summary_path);
            if (fresh)
                std::fprintf(sum, "map,opp,policy,checkpoint,eps,H,seed,starts,captures,"
                                  "capture_rate,timeouts,rmst,median_T,cycles,cycle_frac,"
                                  "same_cell,swap,interceptions,sandwiches,bunching,"
                                  "starts_sha256,p5_hash\n");
        }
        std::vector<int> tids;
        for (const auto& t : split(trace_ids, ','))
            tids.push_back(std::stoi(t));

        for (double eps : eps_values) {
            pm::EvalOptions opt;
            opt.H = H;
            opt.eps = eps;
            opt.seed = seed;
            opt.limit = limit;
            opt.run_id = run_id;
            opt.p5_hash = table ? table->hash() : "-";
            opt.trace_ids = tids;
            if (!traces.empty()) {
                char sub[64];
                std::snprintf(sub, sizeof sub, "/eps_%g", eps);
                opt.trace_dir = eps_values.size() > 1 ? traces + sub : traces;
            }
            const pm::EvalResult r = pm::evaluate(m, *pac, *ghosts, starts, opt);
            for (const auto& e : r.episodes)
                std::fprintf(out, "%s,%g,%s\n", ghosts->name().c_str(), eps,
                             pm::episode_csv_row(e).c_str());
            const pm::EvalSummary& s = r.summary;
            std::printf("%s %s eps=%g: episodes %d capture %.4f rmst %.3f median_T %.1f "
                        "timeouts %d cycles %d interceptions %d sandwiches %d bunching %.4f\n",
                        ghosts->name().c_str(), opp.c_str(), eps, s.episodes, s.capture_rate,
                        s.rmst, s.median_T, s.timeouts, s.cycles, s.interceptions, s.sandwiches,
                        s.bunching);
            if (sum)
                std::fprintf(sum,
                             "%s,%s,%s,%s,%g,%d,%llu,%d,%d,%.6f,%d,%.4f,%.1f,%d,%.4f,%d,%d,%d,%d,"
                             "%.6f,%s,%s\n",
                             m.name().c_str(), opp.c_str(), ghosts->name().c_str(),
                             ghosts->checkpoint().c_str(), eps, H,
                             static_cast<unsigned long long>(seed), s.episodes, s.captures,
                             s.capture_rate, s.timeouts, s.rmst, s.median_T, s.cycles, s.cycle_frac,
                             s.same_cell, s.swap, s.interceptions, s.sandwiches, s.bunching,
                             starts.file_sha256.c_str(), opt.p5_hash.c_str());
        }
        std::fclose(out);
        if (sum) std::fclose(sum);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "pm_eval: %s\n", e.what());
        return 1;
    }
    return 0;
}
