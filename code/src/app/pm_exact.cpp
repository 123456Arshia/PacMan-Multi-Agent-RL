// pm_exact: exact k = 2 computations (ARCHITECTURE.md "Exact module").
//
//   pm_exact --map M --mode eval --pacman P --ghosts G [common options]
//   pm_exact --map M --mode ropt --pacman P [common options]
//   pm_exact --map M --mode disc --pacman P [--gamma 0.99] [--tol 1e-9] [--disc-out FILE]
//            [--store-h all|LIST] [common options]
//
// Common options: --H 100, --report-h 50,100 (default: H), --starts FILE (start-set file, k=2),
// --threads N, --golden-dir DIR (P5 golden files, default configs/), --out CSV (default stdout),
// --per-start CSV (values at H for each start of --starts).
//
// P: P1|P2|P3|P5|P5eta:<eta>. G: G0..G5 or G<i>:<eps> (epsilon-perturbed team).
// eval: V = P(capture within h), RMST = sum_{t<h} (1 - mean V_t) (stationary policy).
// ropt: optimal team knowing P (survival form). disc: discounted optimum, its value, and the
// capture probability and E[min(T, h)] of the policy that is uniform over the optimal set.
#include "exact/exact.hpp"
#include "exact/opponents.hpp"
#include "sim/maze.hpp"
#include "sim/startset.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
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

std::vector<int> int_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) out.push_back(std::stoi(tok));
    return out;
}

int usage() {
    std::fprintf(stderr,
                 "usage: pm_exact --map M --mode eval|ropt|disc --pacman P [--ghosts G] [--H 100]\n"
                 "       [--report-h LIST] [--starts FILE] [--threads N] [--golden-dir DIR]\n"
                 "       [--out CSV] [--per-start CSV] [--gamma G] [--tol T] [--disc-out FILE]\n"
                 "       [--store-h all|LIST]\n");
    return 2;
}

struct Out {
    FILE* f = stdout;
    explicit Out(const std::string& path) {
        if (!path.empty()) {
            f = std::fopen(path.c_str(), "w");
            if (!f) throw std::runtime_error("cannot write " + path);
        }
    }
    ~Out() {
        if (f != stdout) std::fclose(f);
    }
};

std::string fmt(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.9f", v);
    return buf;
}

std::string sci(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.3e", v);
    return buf;
}

} // namespace

int main(int argc, char** argv) {
    std::string map, mode, pacman, ghosts, starts_path, out_path, per_start_path, disc_out,
        store_h = "all", golden_dir = std::string(PM_SOURCE_DIR) + "/configs";
    int H = 100, threads = 0;
    double gamma = 0.99, tol = 1e-9;
    std::vector<int> report_h;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--map")
                map = next();
            else if (a == "--mode")
                mode = next();
            else if (a == "--pacman")
                pacman = next();
            else if (a == "--ghosts")
                ghosts = next();
            else if (a == "--H")
                H = std::stoi(next());
            else if (a == "--report-h")
                report_h = int_list(next());
            else if (a == "--starts")
                starts_path = next();
            else if (a == "--threads")
                threads = std::stoi(next());
            else if (a == "--golden-dir")
                golden_dir = next();
            else if (a == "--out")
                out_path = next();
            else if (a == "--per-start")
                per_start_path = next();
            else if (a == "--gamma")
                gamma = std::stod(next());
            else if (a == "--tol")
                tol = std::stod(next());
            else if (a == "--disc-out")
                disc_out = next();
            else if (a == "--store-h")
                store_h = next();
            else
                return usage();
        } catch (const std::exception& e) {
            std::fprintf(stderr, "pm_exact: %s\n", e.what());
            return usage();
        }
    }
    if (map.empty() || pacman.empty() || (mode != "eval" && mode != "ropt" && mode != "disc") ||
        (mode == "eval" && ghosts.empty()))
        return usage();
    try {
        const auto t0 = std::chrono::steady_clock::now();
        const pm::Maze m = pm::Maze::load(map_path(map));
        const pm::PacmanSpec ps = pm::parse_pacman_spec(pacman);
        std::shared_ptr<const pm::ForcedTable> table;
        if (ps.needs_table())
            table = pm::load_or_build_forced_table(m, pm::forced_table_golden_path(golden_dir, m),
                                                   false, threads);
        const pm::PacmanModel pac = pm::make_pacman_model(pacman, m, table);
        std::unique_ptr<pm::StartSet> starts;
        if (!starts_path.empty())
            starts = std::make_unique<pm::StartSet>(pm::StartSet::load(starts_path, m));
        pm::ExactOptions opt;
        opt.H = H;
        opt.threads = threads;
        opt.starts = starts.get();
        if (report_h.empty()) report_h.push_back(H);
        for (int h : report_h)
            if (h < 0 || h > H) throw std::runtime_error("--report-h outside 0..H");
        auto secs = [&] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        const std::string sfile = starts ? starts_path : "-";
        Out out(out_path);
        std::unique_ptr<Out> per;
        if (!per_start_path.empty()) {
            if (!starts) throw std::runtime_error("--per-start needs --starts");
            per = std::make_unique<Out>(per_start_path);
        }
        auto opt_mean = [](const std::vector<double>& v, int h) {
            return v.empty() ? std::string("") : fmt(v[h]);
        };

        if (mode == "eval") {
            const pm::GhostModel g = pm::make_ghost_model(ghosts, m);
            const pm::ValueCurves vc = pm::evaluate_policy(m, pac, g, opt);
            std::fprintf(out.f, "map,pacman,ghosts,h,V_prot_mean,V_starts_mean,V_default,"
                                "rmst_prot,rmst_starts,prot_count,starts_file,seconds\n");
            for (int h : report_h)
                std::fprintf(out.f, "%s,%s,%s,%d,%s,%s,%s,%.6f,%s,%lld,%s,%.1f\n", m.name().c_str(),
                             pacman.c_str(), ghosts.c_str(), h, fmt(vc.prot_mean[h]).c_str(),
                             opt_mean(vc.start_mean, h).c_str(),
                             opt_mean(vc.default_value, h).c_str(),
                             pm::ValueCurves::rmst(vc.prot_mean, h),
                             starts ? fmt(pm::ValueCurves::rmst(vc.start_mean, h)).c_str() : "",
                             vc.prot_count, sfile.c_str(), secs());
            if (per) {
                std::fprintf(per->f, "start_id,V_H,rmst_H\n");
                for (size_t i = 0; i < starts->ids.size(); i++) {
                    double r = 0;
                    for (int t = 0; t < H; t++)
                        r += 1.0 - vc.start_values[t][i];
                    std::fprintf(per->f, "%d,%.9f,%.6f\n", starts->ids[i], vc.start_values[H][i],
                                 r);
                }
            }
        } else if (mode == "ropt") {
            const pm::RoptResult r = pm::solve_ropt(m, pac, opt);
            std::fprintf(out.f, "map,pacman,h,V_prot_mean,V_starts_mean,V_prot_min,surv_prot_max,"
                                "surv_prot_mean,surv_starts_mean,frac_surv_gt0_unordered,"
                                "V_default,prot_count,starts_file,seconds\n");
            for (int h : report_h)
                std::fprintf(out.f, "%s,%s,%d,%s,%s,%s,%.3e,%.3e,%s,%.6f,%s,%lld,%s,%.1f\n",
                             m.name().c_str(), pacman.c_str(), h, fmt(r.value.prot_mean[h]).c_str(),
                             opt_mean(r.value.start_mean, h).c_str(),
                             fmt(r.value.prot_min[h]).c_str(), 1.0 - r.value.prot_min[h],
                             r.surv_prot_mean[h], starts ? sci(r.surv_start_mean[h]).c_str() : "",
                             r.frac_surv_gt0_unordered[h],
                             opt_mean(r.value.default_value, h).c_str(), r.value.prot_count,
                             sfile.c_str(), secs());
            if (per) {
                std::fprintf(per->f, "start_id,V_H\n");
                for (size_t i = 0; i < starts->ids.size(); i++)
                    std::fprintf(per->f, "%d,%.9f\n", starts->ids[i], r.value.start_values[H][i]);
            }
        } else {
            pm::DiscOptions d;
            d.gamma = gamma;
            d.tol = tol;
            d.out_path = disc_out;
            d.pacman_spec = pacman;
            d.p5_hash = table ? table->hash() : "-";
            if (store_h != "all") d.store_h = int_list(store_h);
            if (!disc_out.empty() && store_h == "all") {
                const double gb = static_cast<double>(m.n()) * m.n() * m.n() * 10.0 * H / 1e9;
                std::fprintf(stderr, "pm_exact: writing all %d horizons, about %.1f GB\n", H, gb);
            }
            const pm::DiscResult r = pm::solve_discounted(m, pac, opt, d);
            std::fprintf(out.f, "map,pacman,gamma,h,value_prot_mean,value_starts_mean,"
                                "capture_prot_mean,capture_starts_mean,rmst_prot,rmst_starts,"
                                "value_default,capture_default,prot_count,starts_file,disc_sha256,"
                                "seconds\n");
            for (int h : report_h)
                std::fprintf(
                    out.f, "%s,%s,%g,%d,%s,%s,%s,%s,%.6f,%s,%s,%s,%lld,%s,%s,%.1f\n",
                    m.name().c_str(), pacman.c_str(), gamma, h, fmt(r.value.prot_mean[h]).c_str(),
                    opt_mean(r.value.start_mean, h).c_str(), fmt(r.capture.prot_mean[h]).c_str(),
                    opt_mean(r.capture.start_mean, h).c_str(), r.mean_min_T.prot_mean[h],
                    opt_mean(r.mean_min_T.start_mean, h).c_str(),
                    opt_mean(r.value.default_value, h).c_str(),
                    opt_mean(r.capture.default_value, h).c_str(), r.value.prot_count, sfile.c_str(),
                    r.file_sha256.empty() ? "-" : r.file_sha256.c_str(), secs());
            if (per) {
                std::fprintf(per->f, "start_id,value_H,capture_H,mean_min_T_H\n");
                for (size_t i = 0; i < starts->ids.size(); i++)
                    std::fprintf(per->f, "%d,%.9f,%.9f,%.6f\n", starts->ids[i],
                                 r.value.start_values[H][i], r.capture.start_values[H][i],
                                 r.mean_min_T.start_values[H][i]);
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "pm_exact: %s\n", e.what());
        return 1;
    }
    return 0;
}
