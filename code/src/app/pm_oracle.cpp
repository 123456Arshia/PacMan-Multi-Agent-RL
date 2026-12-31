// pm_oracle: simultaneous-game capture-time tables (src/exact/sim_table.hpp), their statistics,
// oracle-labelled state sets and oracle reference rollouts (results/imit/PROTOCOL.md).
//
//   pm_oracle --map FILE [--cache DIR] [--threads N] [--golden-dir DIR]
//       [--stats-out FILE]
//           builds (or loads from the cache) T_all and T_p5 and writes one TSV row of statistics
//           (kStatsHeader), including the comparison with the order-(b) table W.
//       [--labels all|p5]  the table used by the two outputs below (default p5)
//       [--dataset-out FILE --traj-states N --unif-states N [--holdout-every K] [--seed S]
//        [--evaders P5[,P3,...]] [--exclude STARTS[,STARTS...]] [--H 100]]
//           an oracle-labelled state set (src/exact/oracle_data.hpp)
//       [--starts FILE --starts-out CSV [--opponents P5[,P3,P1]] [--eval-seed 0] [--H 100]
//        [--limit N]]  (N > 0: only the first N starts, like the evaluator's limit)
//           per start and opponent: W(start), T(start) and one oracle rollout (uniform over A*)
//           with the evaluator's stream Stream("eval-ties", eval seed, start id):
//           map,labels,opponent,start_id,W,T_start,captured,T_episode,left_forced
//
// Tables are cached as <cache>/<map>.<sha12>.<all|p5>.simtable (never committed). W is rebuilt
// each run and checked against its golden file in --golden-dir (default <repo>/configs). At most
// two n^3 uint16 tables are held in memory at a time (plus the n^3 uint8 support table).
// Exit status 0 on success, 1 on errors, 2 on usage.
#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "exact/oracle_data.hpp"
#include "exact/sim_table.hpp"
#include "sim/startset.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifndef PM_SOURCE_DIR
#define PM_SOURCE_DIR "."
#endif

namespace {

const char* kStatsHeader =
    "map\tn\twraps\tprot_tuples\tall_states\t"
    "W_prot_forced\tW_all_forced\t"
    "Tall_prot_forced\tTall_prot_le90\tTall_all_forced\tTall_prot_meanT\tTall_prot_maxT\t"
    "Tall_all_maxT\tTall_mean_opt\tTall_mean_legal\tTall_sweeps\t"
    "Tp5_prot_forced\tTp5_prot_le90\tTp5_all_forced\tTp5_prot_meanT\tTp5_prot_maxT\t"
    "Tp5_all_maxT\tTp5_mean_opt\tTp5_mean_legal\tTp5_sweeps\t"
    "Tp5_eq_W_prot\tTp5_eq_W_all\tTp5_minus_W_prot_mean\tTp5_minus_W_prot_max\t"
    "Tall_eq_Tp5_prot\tTall_minus_Tp5_prot_mean\tTall_minus_Tp5_prot_max\t"
    "viol_W_le_Tp5\tviol_Tp5_le_Tall\tbuild_all_s\tbuild_p5_s\tbuild_W_s\t"
    // Exact counts over the prot_tuples starts (the label rule is applied to these integers).
    "Tall_prot_forced_n\tTall_prot_le90_n\tTp5_prot_forced_n\tTp5_prot_le90_n";

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream in(s);
    while (std::getline(in, cur, sep))
        if (!cur.empty()) out.push_back(cur);
    return out;
}

double frac(long long a, long long b) {
    return b ? static_cast<double>(a) / static_cast<double>(b) : 0.0;
}

int usage() {
    std::fprintf(stderr,
                 "usage: pm_oracle --map FILE [--cache DIR] [--threads N] [--golden-dir DIR]\n"
                 "         [--stats-out FILE] [--labels all|p5]\n"
                 "         [--dataset-out FILE --traj-states N --unif-states N [--holdout-every K]\n"
                 "          [--seed S] [--evaders LIST] [--exclude FILES] [--H 100]]\n"
                 "         [--starts FILE --starts-out CSV [--opponents LIST] [--eval-seed 0]\n"
                 "          [--limit N]]\n");
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    std::string map_path, cache = "scratch/imit_tables", golden = std::string(PM_SOURCE_DIR) + "/configs";
    std::string stats_out, labels = "p5", dataset_out, exclude, starts, starts_out;
    std::string evaders = "P5", opponents = "P5";
    int threads = 0, H = 100;
    pm::OracleDataConfig dc;
    uint64_t eval_seed = 0;
    size_t starts_limit = 0;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (i + 1 >= argc) return usage();
        const std::string v = argv[++i];
        if (a == "--map") map_path = v;
        else if (a == "--cache") cache = v;
        else if (a == "--threads") threads = std::stoi(v);
        else if (a == "--golden-dir") golden = v;
        else if (a == "--stats-out") stats_out = v;
        else if (a == "--labels") labels = v;
        else if (a == "--dataset-out") dataset_out = v;
        else if (a == "--traj-states") dc.traj_states = std::stoi(v);
        else if (a == "--unif-states") dc.unif_states = std::stoi(v);
        else if (a == "--holdout-every") dc.holdout_every = std::stoi(v);
        else if (a == "--seed") dc.seed = std::stoull(v);
        else if (a == "--evaders") evaders = v;
        else if (a == "--exclude") exclude = v;
        else if (a == "--H") H = std::stoi(v);
        else if (a == "--starts") starts = v;
        else if (a == "--starts-out") starts_out = v;
        else if (a == "--opponents") opponents = v;
        else if (a == "--eval-seed") eval_seed = std::stoull(v);
        else if (a == "--limit") starts_limit = static_cast<size_t>(std::stoul(v));
        else return usage();
    }
    if (map_path.empty()) return usage();
    if (starts.empty() != starts_out.empty()) return usage();
    try {
        const pm::Maze m = pm::Maze::load(map_path);
        const pm::EvaderSet lab = pm::parse_evader_set(labels);
        const auto t0 = std::chrono::steady_clock::now();
        auto secs = [&] {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        auto build_w = [&] {
            return pm::load_or_build_forced_table(m, pm::forced_table_golden_path(golden, m), false,
                                                  threads);
        };

        if (!stats_out.empty()) {
            // 1. T_all (cached to disk, then released while W and T_p5 are compared).
            bool built_all = false, built_p5 = false;
            pm::SimTableStats sa;
            int sweeps_all = 0;
            double b_all = 0.0;
            {
                const pm::SimTable ta = pm::load_or_build_sim_table(m, pm::EvaderSet::All, cache,
                                                                    nullptr, threads, &built_all);
                sa = pm::sim_table_stats(m, ta, nullptr, threads);
                sweeps_all = ta.sweeps();
                b_all = ta.build_seconds();
            }
            std::fprintf(stderr, "pm_oracle %s: T_all %s (%.1fs)\n", m.name().c_str(),
                         built_all ? "built" : "cached", secs());
            // 2. W, the support table, T_p5.
            std::shared_ptr<const pm::ForcedTable> w = build_w();
            const double b_w = w->build_seconds();
            std::optional<std::vector<uint8_t>> sup(pm::p5_support_table(m, *w, threads));
            pm::SimTable tp;
            const std::string p5_path = pm::sim_table_cache_path(cache, m, pm::EvaderSet::P5);
            if (std::filesystem::exists(p5_path)) {
                tp = pm::SimTable::load(p5_path, m, pm::EvaderSet::P5);
            } else {
                tp = pm::SimTable::build(m, pm::EvaderSet::P5, &*sup, threads);
                std::filesystem::create_directories(cache);
                tp.save(p5_path);
                built_p5 = true;
            }
            const pm::SimTableStats sp = pm::sim_table_stats(m, tp, &*sup, threads);
            sup.reset();
            const pm::TableCompare cw = pm::compare_tables(m, w->data(), tp.data());
            const long long w_prot_forced = cw.prot_lo_forced, w_all_forced = cw.all_lo_forced;
            w.reset();
            std::fprintf(stderr, "pm_oracle %s: T_p5 %s (%.1fs)\n", m.name().c_str(),
                         built_p5 ? "built" : "cached", secs());
            // 3. T_p5 against T_all.
            pm::TableCompare ca;
            {
                const pm::SimTable ta = pm::SimTable::load(
                    pm::sim_table_cache_path(cache, m, pm::EvaderSet::All), m, pm::EvaderSet::All);
                ca = pm::compare_tables(m, tp.data(), ta.data());
            }
            std::ofstream f(stats_out);
            if (!f) throw std::runtime_error("cannot write " + stats_out);
            char buf[4096];
            std::snprintf(
                buf, sizeof buf,
                "%s\t%d\t%d\t%lld\t%lld\t"
                "%.6f\t%.6f\t"
                "%.6f\t%.6f\t%.6f\t%.3f\t%d\t%d\t%.3f\t%.3f\t%d\t"
                "%.6f\t%.6f\t%.6f\t%.3f\t%d\t%d\t%.3f\t%.3f\t%d\t"
                "%.6f\t%.6f\t%.4f\t%d\t"
                "%.6f\t%.4f\t%d\t"
                "%lld\t%lld\t%.2f\t%.2f\t%.2f\t"
                "%lld\t%lld\t%lld\t%lld",
                m.name().c_str(), m.n(), m.wraps() ? 1 : 0, sa.prot, sa.all,
                frac(w_prot_forced, cw.prot), frac(w_all_forced, cw.all),
                frac(sa.prot_forced, sa.prot), frac(sa.prot_le90, sa.prot),
                frac(sa.all_forced, sa.all), sa.prot_mean_T, sa.prot_max_T, sa.all_max_T,
                sa.all_mean_optimal, sa.all_mean_legal, sweeps_all,
                frac(sp.prot_forced, sp.prot), frac(sp.prot_le90, sp.prot),
                frac(sp.all_forced, sp.all), sp.prot_mean_T, sp.prot_max_T, sp.all_max_T,
                sp.all_mean_optimal, sp.all_mean_legal, tp.sweeps(),
                frac(cw.prot_equal, cw.prot_lo_forced), frac(cw.all_equal, cw.all_lo_forced),
                cw.prot_mean_gap, cw.prot_max_gap,
                frac(ca.prot_equal, ca.prot_lo_forced), ca.prot_mean_gap, ca.prot_max_gap,
                cw.violations, ca.violations, built_all ? b_all : -1.0,
                built_p5 ? tp.build_seconds() : -1.0, b_w,
                sa.prot_forced, sa.prot_le90, sp.prot_forced, sp.prot_le90);
            if (sp.prot != sa.prot) throw std::runtime_error("pm_oracle: start counts differ");
            f << kStatsHeader << "\n" << buf << "\n";
            std::fprintf(stderr, "pm_oracle %s: stats written (%.1fs)\n", m.name().c_str(), secs());
        }

        if (dataset_out.empty() && starts.empty()) return 0;

        std::shared_ptr<const pm::ForcedTable> w = build_w();
        const pm::SimTable t = pm::load_or_build_sim_table(m, lab, cache, w.get(), threads);
        const pm::OracleContext ctx{m, t, w};

        if (!dataset_out.empty()) {
            dc.H = H;
            dc.traj_evaders = split(evaders, ',');
            std::vector<pm::StartSet> excluded;
            for (const std::string& e : split(exclude, ','))
                excluded.push_back(pm::StartSet::load(e, m));
            const pm::OracleDataset d = pm::generate_oracle_dataset(ctx, dc, excluded);
            d.save(dataset_out);
            long long held = 0, traj = 0;
            for (const auto& o : d.samples) {
                held += o.heldout != 0;
                traj += o.kind == 0;
            }
            std::fprintf(stderr,
                         "pm_oracle %s: dataset %s: %zu samples (%lld trajectory, %lld held-out), "
                         "%lld starts (%lld left the forced set, %lld timeouts), %lld held-out "
                         "marked as trained positions (%.1fs)\n",
                         m.name().c_str(), dataset_out.c_str(), d.samples.size(), traj, held,
                         static_cast<long long>(d.traj_starts),
                         static_cast<long long>(d.traj_left_forced),
                         static_cast<long long>(d.traj_timeouts),
                         static_cast<long long>(d.heldout_seen), secs());
        }

        if (!starts.empty()) {
            const pm::StartSet ss = pm::StartSet::load(starts, m);
            if (ss.k != 2) throw std::runtime_error("pm_oracle: start set must have k = 2");
            std::ofstream f(starts_out);
            if (!f) throw std::runtime_error("cannot write " + starts_out);
            f << "map,labels,opponent,start_id,W,T_start,captured,T_episode,left_forced\n";
            // The evaluator's limit: the first `limit` starts of the file.
            const size_t count =
                starts_limit > 0 ? std::min(starts_limit, ss.starts.size()) : ss.starts.size();
            for (const std::string& opp : split(opponents, ',')) {
                auto pac = pm::make_pacman(opp, m, w);
                for (size_t i = 0; i < count; i++) {
                    const pm::State& s = ss.starts[i];
                    pm::Stream rng(pm::stream_key("eval-ties", eval_seed,
                                                  static_cast<uint64_t>(ss.ids[i])));
                    const pm::RolloutResult r = pm::oracle_rollout(ctx, *pac, s, H, rng);
                    const uint16_t wv = w->at(s.pac, s.ghost[0], s.ghost[1]);
                    const uint16_t tv = t.at(s);
                    f << m.name() << ',' << labels << ',' << opp << ',' << ss.ids[i] << ','
                      << (wv == pm::ForcedTable::kNotForced ? -1 : int(wv)) << ','
                      << (tv == pm::SimTable::kNotForced ? -1 : int(tv)) << ','
                      << (r.captured ? 1 : 0) << ',' << r.T << ',' << (r.left_forced ? 1 : 0)
                      << '\n';
                }
            }
            std::fprintf(stderr, "pm_oracle %s: %s written (%.1fs)\n", m.name().c_str(),
                         starts_out.c_str(), secs());
        }
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "pm_oracle: %s\n", ex.what());
        return 1;
    }
}
