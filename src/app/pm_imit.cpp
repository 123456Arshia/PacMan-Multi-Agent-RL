// pm_imit: supervised imitation of the simultaneous-game oracle (src/rl/oracle_imit.hpp,
// results/imit/PROTOCOL.md). Arguments are key=value pairs after the mode.
//
//   pm_imit train head=shared|independent|joint obs=plain|ego|ego+dist seed=S data_dir=DIR
//                 out_dir=DIR [labels=p5] [epochs=30] [batch=256] [lr=1e-3] [lr_final=1e-4]
//                 [threads=1] [H=100] [train_maps=maps/e3/train_maps.txt]
//                 [val_maps=maps/e3/val_set.txt] [train_limit=0] [monitor_per_group=500]
//                 [arch=base|s1|deep] [width=1] [fc=64] [eval_every=1] [resume=0]
//       trains on the training maps' labelled states, selects the epoch with the best
//       oracle-valid rate on the validation maps' states; writes train_log.csv, best.pt, last.pt,
//       train.txt into out_dir. arch / width / fc / eval_every are the opt-in keys of the
//       diagnostics (results/imitdiag/PROTOCOL.md, rl/oracle_imit.hpp ImitNetX): any non-default
//       network is stored as a pm-imit-x-v1 snapshot, which `states` and `episodes` load like the
//       others. With the defaults nothing changes. resume=1 (results/imitm1/PROTOCOL.md):
//       out_dir/ckpt.pt is written after every epoch; a run started again with the same keys
//       continues after the last finished epoch and gives the same files (but the seconds).
//
//   pm_imit states model=PATH name=LABEL split=NAME maps=LIST data_dir=DIR out=CSV [labels=p5]
//                  [H=100] [threads=1]
//       oracle-valid rate and regret of the greedy joint action on every labelled state of the
//       listed maps, per (map, kind, subset):
//       model,split,map,kind,subset,n,valid,valid_rate,g0_valid_rate,g1_valid_rate,lost_rate,
//       mean_regret,nll
//
//   pm_imit episodes set=FILE split=NAME policies='LABEL=SPEC;LABEL=SPEC...' out=CSV
//                    [opponents=P5,P3,P1] [oracle_dir=DIR] [episodes_dir=DIR] [eval_seed=0]
//                    [H=100] [limit=0] [threads=1] [golden_dir=<repo>/configs]
//                    [tables=DIR] [labels=p5]
//       full episodes with the existing evaluator (greedy, eval-ties seed) on every line of a
//       '<map> <starts> <opponent>' set file (the file's opponent column is replaced by
//       `opponents`). SPEC: imit:PATH, snapshot:PATH, heuristic:G4, ... T(start) for the excess
//       steps is read from <oracle_dir>/oracle_<map>.csv (pm_oracle --starts-out) when given.
//       policy,spec,split,map,opponent,episodes,captures,capture_rate,timeouts,rmst,
//       mean_T_captured,excess_n,mean_excess,max_excess,seconds,onpolicy_steps,onpolicy_forced,
//       onpolicy_valid,onpolicy_valid_rate,onpolicy_lost
//       With tables=DIR (the sim-table cache; the map's table is loaded, or built and cached)
//       the on-policy columns score the policy's own actions along its own episodes: decisions,
//       decisions in states with finite T, of those the joint actions in A*(s), their rate, and
//       the joint actions that leave the forced set. Without tables= they are 0.
//       The order-(b) table W of every map is rebuilt in each process (tables are never
//       stored), which dominates the time on large maps; pass several policies per process.
//
//   pm_imit obsdiag maps=LIST tables=DIR out_dir=DIR [data_dir=DIR] [labels=p5] [H=100]
//                   [threads=4] [golden_dir=<repo>/configs]
//       diagnostic D1 (rl/imit_diag.hpp): for every listed map, over ALL ordered non-terminal
//       states with finite T, how often two states give the same network input but have no
//       common optimal action (per observation variant; joint and per ghost), and how often
//       A*(s) is not a product set. Writes obs_maps.csv, obs_collisions.csv, obs_check.txt.
//       Exit status 1 if the cheap input keys disagree with the hashes of the real encoder.
//
//   pm_imit dagger train_set=SETFILE data_dir=DIR tables=DIR out_dir=DIR [head=shared]
//                  [obs=ego+dist] [arch=base] [width=1] [fc=64] [seed=0] [rounds=4] [epochs0=40]
//                  [lr=1e-3] [lr_final=1e-4] [round_epochs=15] [round_lr=5e-4]
//                  [round_lr_final=1e-4] [batch=256] [starts_per_round=100] [eval_limit=100]
//                  [eval_seed=0] [init=SNAPSHOT] [labels=p5] [H=100] [threads=1] [golden_dir=...]
//                  [resume=0] [exclude_heldout=0] [control_of=DIR] [control_wait=0]
//       diagnostic D3 (rl/imit_diag.hpp): DAgger on the maps of a '<map> <starts> <opponent>'
//       set file. Round 0 trains on the labelled state sets (or loads init=); every later round
//       rolls the current policy out vs P5 from fresh protocol-R starts (never a start of the
//       set's start files), labels the visited states with A*(s) from the tables, adds them and
//       continues training. Writes dagger_log.csv, dagger_bench.csv, round_<r>.pt, last.pt,
//       dagger.txt.
//       Opt-in keys of results/imitm1/PROTOCOL.md (rl/imit_diag.hpp DaggerConfig): resume=1
//       checkpoints every epoch and continues an interrupted run with the same results;
//       exclude_heldout=1 never adds a novel held-out state or a benchmark start to the DAgger
//       data; control_of=DIR makes the run a control without DAgger states that trains on the
//       original states for the gradient steps of the DAgger run in DIR (exit status 3 if DIR
//       has not finished the needed round after control_wait seconds; start again later).
//
// Exit status 0 on success, 1 on errors, 2 on usage, 3 a control run that must wait.
#include "exact/opponents.hpp"
#include "rl/imit_diag.hpp"
#include "rl/oracle_imit.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#ifndef PM_SOURCE_DIR
#define PM_SOURCE_DIR "."
#endif

namespace {

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream in(s);
    while (std::getline(in, cur, sep))
        if (!cur.empty()) out.push_back(cur);
    return out;
}

std::string take(pm::KeyValues& kv, const std::string& key, const std::string& def,
                 bool required = false) {
    auto it = kv.find(key);
    if (it == kv.end()) {
        if (required) throw std::invalid_argument("missing key '" + key + "'");
        return def;
    }
    const std::string v = it->second;
    kv.erase(it);
    return v;
}

void no_more(const pm::KeyValues& kv) {
    if (!kv.empty()) throw std::invalid_argument("unknown key '" + kv.begin()->first + "'");
}

int run_states(pm::KeyValues kv) {
    const std::string model_path = take(kv, "model", "", true), name = take(kv, "name", "", true);
    const std::string split_name = take(kv, "split", "", true), maps = take(kv, "maps", "", true);
    const std::string data_dir = take(kv, "data_dir", "", true), out = take(kv, "out", "", true);
    const std::string labels = take(kv, "labels", "p5");
    const int H = std::stoi(take(kv, "H", "100")), threads = std::stoi(take(kv, "threads", "1"));
    no_more(kv);
    auto model = pm::ImitModel::load(model_path, H, threads);
    const auto data = pm::load_imit_maps(maps, data_dir, labels, H, PM_SOURCE_DIR);
    const auto groups = pm::eval_states(*model, data);
    std::ofstream f(out);
    if (!f) throw std::runtime_error("cannot write " + out);
    f << "model,split,map,kind,subset,n,valid,valid_rate,g0_valid_rate,g1_valid_rate,lost_rate,"
         "mean_regret,nll\n";
    char buf[512];
    for (const pm::StateGroup& g : groups) {
        const double n = static_cast<double>(g.m.n);
        std::snprintf(buf, sizeof buf, "%s,%s,%s,%s,%s,%lld,%lld,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                      name.c_str(), split_name.c_str(), g.map.c_str(),
                      g.kind == 0 ? "trajectory" : "uniform", pm::imit_subset_name(g.heldout),
                      static_cast<long long>(g.m.n), static_cast<long long>(g.m.valid),
                      g.m.valid_rate(), g.m.g0_valid / n, g.m.g1_valid / n, g.m.lost / n,
                      g.m.mean_regret(), g.m.nll_sum / n);
        f << buf;
    }
    const pm::StateMetrics all = pm::pool(groups);
    std::fprintf(stderr, "pm_imit states %s on %s: %lld states, valid %.4f, regret %.3f\n",
                 name.c_str(), split_name.c_str(), static_cast<long long>(all.n), all.valid_rate(),
                 all.mean_regret());
    return 0;
}

int run_episodes(pm::KeyValues kv) {
    const std::string set = take(kv, "set", "", true), split_name = take(kv, "split", "", true);
    const std::string policies = take(kv, "policies", "", true), out = take(kv, "out", "", true);
    const std::string opponents = take(kv, "opponents", "P5,P3,P1");
    const std::string oracle_dir = take(kv, "oracle_dir", "");
    const std::string episodes_dir = take(kv, "episodes_dir", "");
    const std::string golden = take(kv, "golden_dir", std::string(PM_SOURCE_DIR) + "/configs");
    const uint64_t eval_seed = std::stoull(take(kv, "eval_seed", "0"));
    const int H = std::stoi(take(kv, "H", "100")), limit = std::stoi(take(kv, "limit", "0"));
    const int threads = std::stoi(take(kv, "threads", "1"));
    const std::string tables = take(kv, "tables", "");
    const std::string labels = take(kv, "labels", "p5");
    no_more(kv);
    const pm::EvaderSet lab = pm::parse_evader_set(labels);

    struct Pol {
        std::string label, spec;
        std::unique_ptr<pm::EvalPolicy> policy;
    };
    std::vector<Pol> pols;
    for (const std::string& item : split(policies, ';')) {
        const size_t eq = item.find('=');
        if (eq == std::string::npos) throw std::invalid_argument("bad policy '" + item + "'");
        Pol p;
        p.label = item.substr(0, eq);
        p.spec = item.substr(eq + 1);
        p.policy = pm::make_imit_eval_policy(p.spec, H, threads);
        pols.push_back(std::move(p));
    }
    const std::vector<std::string> opps = split(opponents, ',');
    const auto lines = pm::load_val_set(pm::resolve_path(set, PM_SOURCE_DIR), PM_SOURCE_DIR);
    if (!episodes_dir.empty()) std::filesystem::create_directories(episodes_dir);
    std::ofstream f(out);
    if (!f) throw std::runtime_error("cannot write " + out);
    f << "policy,spec,split,map,opponent,episodes,captures,capture_rate,timeouts,rmst,"
         "mean_T_captured,excess_n,mean_excess,max_excess,seconds,"
         "onpolicy_steps,onpolicy_forced,onpolicy_valid,onpolicy_valid_rate,onpolicy_lost\n";
    char buf[1024];
    for (const pm::ValSetLine& line : lines) {
        const pm::Maze m = pm::Maze::load(line.map);
        const pm::StartSet starts = pm::StartSet::load(line.starts, m);
        std::shared_ptr<const pm::ForcedTable> w;
        std::vector<std::pair<int, int>> T;
        if (!oracle_dir.empty())
            T = pm::load_start_times(oracle_dir + "/oracle_" + m.name() + ".csv");
        auto need_w = [&] {
            if (!w)
                w = pm::load_or_build_forced_table(m, pm::forced_table_golden_path(golden, m),
                                                   false, threads);
        };
        // The oracle tables of this map for the on-policy check (optional).
        std::optional<pm::SimTable> table;
        std::optional<pm::OracleContext> ctx;
        if (!tables.empty()) {
            if (lab == pm::EvaderSet::P5) need_w();
            table.emplace(pm::load_or_build_sim_table(m, lab, tables, w.get(), threads));
            ctx.emplace(pm::OracleContext{m, *table, w});
        }
        for (const std::string& opp : opps) {
            if (pm::parse_pacman_spec(opp).needs_table()) need_w();
            auto pac = pm::make_pacman(opp, m, w);
            for (Pol& p : pols) {
                std::vector<pm::EpisodeRecord> eps;
                const pm::ImitEpisodeRow r = pm::run_imit_episodes(m, *pac, *p.policy, starts, T,
                                                                   H, eval_seed, limit, &eps,
                                                                   ctx ? &*ctx : nullptr);
                std::snprintf(buf, sizeof buf,
                              "%s,%s,%s,%s,%s,%d,%d,%.6f,%d,%.4f,%.4f,%d,%.4f,%d,%.2f,"
                              "%lld,%lld,%lld,%.6f,%lld\n",
                              p.label.c_str(), r.policy.c_str(), split_name.c_str(),
                              r.map.c_str(), opp.c_str(), r.episodes, r.captures, r.capture_rate,
                              r.timeouts, r.rmst, r.mean_T_captured, r.excess_n, r.mean_excess,
                              r.max_excess, r.seconds,
                              static_cast<long long>(r.onpolicy.steps),
                              static_cast<long long>(r.onpolicy.forced),
                              static_cast<long long>(r.onpolicy.valid), r.onpolicy.valid_rate(),
                              static_cast<long long>(r.onpolicy.lost));
                f << buf;
                f.flush();
                if (!episodes_dir.empty()) {
                    std::ofstream ef(episodes_dir + "/" + p.label + "." + m.name() + "." + opp +
                                     ".csv");
                    ef << pm::episode_csv_header() << "\n";
                    for (const auto& e : eps)
                        ef << pm::episode_csv_row(e) << "\n";
                }
                std::fprintf(stderr, "pm_imit episodes %s %s vs %s: capture %.4f (%d), excess "
                                     "%.2f (%.1fs)\n",
                             p.label.c_str(), r.map.c_str(), opp.c_str(), r.capture_rate,
                             r.episodes, r.mean_excess, r.seconds);
            }
        }
    }
    return 0;
}

int run_obsdiag(pm::KeyValues kv) {
    pm::ObsDiagConfig c;
    c.maps = take(kv, "maps", "", true);
    c.tables = take(kv, "tables", "", true);
    c.out_dir = take(kv, "out_dir", "", true);
    c.data_dir = take(kv, "data_dir", "");
    c.labels = take(kv, "labels", "p5");
    c.H = std::stoi(take(kv, "H", "100"));
    c.threads = std::stoi(take(kv, "threads", "4"));
    c.golden_dir = take(kv, "golden_dir", std::string(PM_SOURCE_DIR) + "/configs");
    no_more(kv);
    const int failed = pm::run_obs_diag(c, PM_SOURCE_DIR);
    if (failed) std::fprintf(stderr, "pm_imit obsdiag: %d key/hash checks failed\n", failed);
    return failed ? 1 : 0;
}

int usage() {
    std::fprintf(stderr, "usage: pm_imit train|states|episodes|obsdiag|dagger key=value ... (see "
                         "the header of src/app/pm_imit.cpp)\n");
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    const std::string mode = argv[1];
    std::vector<std::string> overrides;
    for (int i = 2; i < argc; i++)
        overrides.push_back(argv[i]);
    try {
        pm::KeyValues kv;
        pm::apply_overrides(kv, overrides);
        if (mode == "train") {
            const pm::ImitTrainConfig cfg = pm::imit_train_config_from(kv);
            const pm::ImitTrainResult r = pm::run_imit_training(cfg, PM_SOURCE_DIR, true);
            std::printf("imit %s/%s seed %llu: best epoch %d, validation-map valid rate %.4f; "
                        "%lld train states; %.0fs\n",
                        cfg.head.c_str(), cfg.obs.c_str(),
                        static_cast<unsigned long long>(cfg.seed), r.best_epoch, r.best_val_valid,
                        static_cast<long long>(r.train_states), r.wall_seconds);
            return 0;
        }
        if (mode == "obsdiag") return run_obsdiag(kv);
        if (mode == "dagger") {
            const pm::DaggerConfig cfg = pm::dagger_config_from(kv);
            pm::DaggerResult r;
            try {
                r = pm::run_dagger(cfg, PM_SOURCE_DIR, true);
            } catch (const pm::DaggerWaiting& w) {
                std::fprintf(stderr, "pm_imit: %s\n", w.what());
                return 3;
            }
            std::printf("dagger %s/%s: %zu rounds, final benchmark catch %.4f; %.0fs\n",
                        cfg.head.c_str(), cfg.obs.c_str(), r.rounds.size(),
                        r.rounds.back().bench_capture_rate, r.wall_seconds);
            return 0;
        }
        if (mode == "states") return run_states(kv);
        if (mode == "episodes") return run_episodes(kv);
        return usage();
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "pm_imit: %s\n", ex.what());
        return 1;
    }
}
