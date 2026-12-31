// pm_baselines: scripted ghost teams G0-G5 x epsilon on a start-set file (plan 5.3, 6.5).
//
//   pm_baselines --map M --opp P --starts FILE --out CSV [--eps-grid 0,0.1,0.2,0.3,0.4,0.5]
//                [--policies G0..G5 | G1,G3,...] [--H 100] [--seed 0] [--threads N]
//                [--golden-dir DIR] [--episodes-out CSV]
//
// One episode per start and (policy, eps). Randomness: a single stream per episode,
// Stream(stream_key("eval-ties", seed, start_id)), shared by Pac-Man's ties (and P5-eta's
// perturbation) and the ghost team's ties and evaluation-epsilon draws, drawn in step order:
// in every step Pac-Man acts first, then the team (base rule, then the epsilon draws of ghosts
// 0..k-1, as in EpsilonTeam; the draws are made for every eps including 0).
//
// Per (policy, eps): capture rate within H, timeouts, RMST = mean of min(T, H), median T among
// captures (mean of the two middle values for an even count), and capture types.
#include "exact/opponents.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"
#include "sim/startset.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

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

// "G0..G5" (range) or a comma list of rules.
std::vector<std::string> parse_policies(const std::string& s) {
    const size_t dots = s.find("..");
    if (dots != std::string::npos) {
        const std::string a = s.substr(0, dots), b = s.substr(dots + 2);
        if (a.size() != 2 || b.size() != 2 || a[0] != 'G' || b[0] != 'G' || a[1] > b[1] ||
            a[1] < '0' || b[1] > '5')
            throw std::runtime_error("bad policy range " + s);
        std::vector<std::string> out;
        for (char c = a[1]; c <= b[1]; c++)
            out.push_back(std::string("G") + c);
        return out;
    }
    std::vector<std::string> out = split(s, ',');
    for (const auto& p : out)
        if (p.size() != 2 || p[0] != 'G' || p[1] < '0' || p[1] > '5')
            throw std::runtime_error("bad policy " + p);
    return out;
}

int usage() {
    std::fprintf(stderr,
                 "usage: pm_baselines --map M --opp P --starts FILE --out CSV [--eps-grid LIST]\n"
                 "       [--policies G0..G5|LIST] [--H 100] [--seed 0] [--threads N]\n"
                 "       [--golden-dir DIR] [--episodes-out CSV]\n");
    return 2;
}

struct Episode {
    bool captured = false;
    int T = 0; // steps taken (capture step if captured, else H)
    pm::CaptureType type = pm::CaptureType::None;
};

Episode run_episode(const pm::Maze& m, pm::PacmanPolicy& pac, pm::GhostTeamPolicy& team,
                    const pm::State& start, uint64_t seed, int start_id, int H) {
    pm::Stream rng(pm::stream_key("eval-ties", seed, static_cast<uint64_t>(start_id)));
    pm::State s = start;
    s.t = 0;
    Episode e;
    while (true) {
        const int pa = pac.act(m, s, rng);
        int ga[pm::kMaxGhosts] = {0, 0, 0, 0};
        team.act(m, s, rng, ga);
        const pm::StepResult r = pm::step(m, s, pa, ga, H);
        s = r.next;
        if (r.done) {
            e.captured = r.captured;
            e.T = s.t;
            e.type = r.type;
            return e;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    std::string map, opp, starts_path, out_path, episodes_path,
        eps_grid = "0,0.1,0.2,0.3,0.4,0.5", policies = "G0..G5",
        golden_dir = std::string(PM_SOURCE_DIR) + "/configs";
    int H = 100, threads = 0;
    uint64_t seed = 0;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--map")
                map = next();
            else if (a == "--opp")
                opp = next();
            else if (a == "--starts")
                starts_path = next();
            else if (a == "--out")
                out_path = next();
            else if (a == "--episodes-out")
                episodes_path = next();
            else if (a == "--eps-grid")
                eps_grid = next();
            else if (a == "--policies")
                policies = next();
            else if (a == "--H")
                H = std::stoi(next());
            else if (a == "--seed")
                seed = std::stoull(next());
            else if (a == "--threads")
                threads = std::stoi(next());
            else if (a == "--golden-dir")
                golden_dir = next();
            else
                return usage();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "pm_baselines: %s\n", e.what());
            return usage();
        }
    }
    if (map.empty() || opp.empty() || starts_path.empty() || out_path.empty()) return usage();
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const pm::Maze m = pm::Maze::load(map_path(map));
        const pm::StartSet starts = pm::StartSet::load(starts_path, m);
        const pm::PacmanSpec ps = pm::parse_pacman_spec(opp);
        std::shared_ptr<const pm::ForcedTable> table;
        if (ps.needs_table())
            table = pm::load_or_build_forced_table(m, pm::forced_table_golden_path(golden_dir, m),
                                                   false, threads);
        const std::vector<std::string> rules = parse_policies(policies);
        std::vector<double> eps_list;
        for (const auto& e : split(eps_grid, ',')) {
            const double v = std::stod(e);
            if (!(v >= 0.0 && v <= 1.0)) throw std::runtime_error("eps outside [0,1]: " + e);
            eps_list.push_back(v);
        }
        const int ns = static_cast<int>(starts.starts.size());
        const int nt = threads > 0 ? threads :
#ifdef _OPENMP
                                   omp_get_max_threads();
#else
                                   1;
#endif

        FILE* out = std::fopen(out_path.c_str(), "w");
        if (!out) throw std::runtime_error("cannot write " + out_path);
        FILE* eout = nullptr;
        if (!episodes_path.empty()) {
            eout = std::fopen(episodes_path.c_str(), "w");
            if (!eout) throw std::runtime_error("cannot write " + episodes_path);
            std::fprintf(eout, "map,opp,policy,eps,start_id,captured,T,type\n");
        }
        std::fprintf(out, "map,opp,policy,eps,H,seed,starts,captures,capture_rate,timeouts,rmst,"
                          "median_T,mean_T_captured,same_cell,swap,starts_sha256,p5_hash\n");
        for (const std::string& rule : rules) {
            for (double eps : eps_list) {
                char spec[64];
                std::snprintf(spec, sizeof spec, "%s:%.17g", rule.c_str(), eps);
                std::vector<Episode> eps_res(ns);
                std::exception_ptr err;
#pragma omp parallel num_threads(nt)
                {
                    try {
                        auto pac = pm::make_pacman(opp, m, table);
                        auto team = pm::make_ghost_team(spec);
#pragma omp for schedule(dynamic, 4)
                        for (int i = 0; i < ns; i++)
                            eps_res[i] = run_episode(m, *pac, *team, starts.starts[i], seed,
                                                     starts.ids[i], H);
                    } catch (...) {
#pragma omp critical
                        if (!err) err = std::current_exception();
                    }
                }
                if (err) std::rethrow_exception(err);
                long captures = 0, same = 0, swp = 0;
                double rmst = 0, sumT = 0;
                std::vector<int> Ts;
                for (int i = 0; i < ns; i++) {
                    const Episode& e = eps_res[i];
                    rmst += std::min(e.T, H);
                    if (e.captured) {
                        captures++;
                        sumT += e.T;
                        Ts.push_back(e.T);
                        same += e.type == pm::CaptureType::SameCell;
                        swp += e.type == pm::CaptureType::Swap;
                    }
                    if (eout)
                        std::fprintf(eout, "%s,%s,%s,%g,%d,%d,%d,%s\n", m.name().c_str(),
                                     opp.c_str(), rule.c_str(), eps, starts.ids[i],
                                     e.captured ? 1 : 0, e.T,
                                     e.type == pm::CaptureType::SameCell ? "same"
                                     : e.type == pm::CaptureType::Swap   ? "swap"
                                                                         : "none");
                }
                std::sort(Ts.begin(), Ts.end());
                std::string median, meanT;
                if (!Ts.empty()) {
                    const size_t c = Ts.size();
                    const double med = c % 2 ? Ts[c / 2] : 0.5 * (Ts[c / 2 - 1] + Ts[c / 2]);
                    char b1[32], b2[32];
                    std::snprintf(b1, sizeof b1, "%.1f", med);
                    std::snprintf(b2, sizeof b2, "%.3f", sumT / static_cast<double>(c));
                    median = b1;
                    meanT = b2;
                }
                std::fprintf(out, "%s,%s,%s,%g,%d,%llu,%d,%ld,%.6f,%ld,%.4f,%s,%s,%ld,%ld,%s,%s\n",
                             m.name().c_str(), opp.c_str(), rule.c_str(), eps, H,
                             static_cast<unsigned long long>(seed), ns, captures,
                             static_cast<double>(captures) / ns, ns - captures, rmst / ns,
                             median.c_str(), meanT.c_str(), same, swp, starts.file_sha256.c_str(),
                             table ? table->hash().c_str() : "-");
                std::fflush(out);
                std::fprintf(
                    stderr, "%s %s eps=%g: capture %.3f rmst %.2f (%.1fs)\n", opp.c_str(),
                    rule.c_str(), eps, static_cast<double>(captures) / ns, rmst / ns,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        std::fclose(out);
        if (eout) std::fclose(eout);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "pm_baselines: %s\n", e.what());
        return 1;
    }
    return 0;
}
