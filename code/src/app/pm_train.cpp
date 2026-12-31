// pm_train: one training run (ARCHITECTURE.md "Trainer"; keys and outputs in src/rl/trainer.hpp).
//
//   pm_train --config FILE [--set key=value]... [--out-dir DIR] [--overwrite] [--quiet]
//
// --set overrides a config key (repeatable); --out-dir is shorthand for --set out_dir=DIR.
// An out_dir that already holds run outputs (snapshots, run.txt, val.csv, train_log.csv) is an
// error unless --overwrite, which deletes those outputs before the run starts.
// Relative paths in the config resolve against the current directory, then the repository root.
// Multi-map training: --set maps_file=LIST --set opponent_mix=P5:0.8,P3:0.2 --set val_set=FILE
// Opponent curriculum (instead of opponent_mix): --set 'opponent_schedule=0=P1:1;300000=P5:1'
// (keys and file formats in src/rl/trainer.hpp; without them the run is the single-map run).
// Resumable runs (--set ckpt_every=STEPS, results/rlinit/PROTOCOL.md): start the same command
// again; a run that finds out_dir/ckpt.pt continues from it (--overwrite starts over). The other
// opt-in keys of that experiment (init, combine, calibrate, target, behavior, snap_at, td_log,
// net_width, net_fc, warmup_eps) are described in src/rl/trainer.hpp.
// Exit status: 0 on success, 3 if the run stopped with FAILED_divergence, 1 on errors, 2 on usage.
#include "rl/trainer.hpp"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#ifndef PM_SOURCE_DIR
#define PM_SOURCE_DIR "."
#endif

namespace {

int usage() {
    std::fprintf(stderr,
                 "usage: pm_train --config FILE [--set key=value]... [--out-dir DIR] [--overwrite] "
                 "[--quiet]\n");
    return 2;
}

} // namespace

int main(int argc, char** argv) {
    std::string config;
    std::vector<std::string> overrides;
    bool quiet = false;
    bool overwrite = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if ((a == "--config" || a == "--set" || a == "--out-dir") && i + 1 >= argc) return usage();
        if (a == "--config")
            config = argv[++i];
        else if (a == "--set")
            overrides.push_back(argv[++i]);
        else if (a == "--out-dir")
            overrides.push_back(std::string("out_dir=") + argv[++i]);
        else if (a == "--quiet")
            quiet = true;
        else if (a == "--overwrite")
            overwrite = true;
        else
            return usage();
    }
    if (config.empty()) return usage();
    try {
        pm::KeyValues kv = pm::load_key_values(pm::resolve_path(config, PM_SOURCE_DIR));
        pm::apply_overrides(kv, overrides);
        const pm::TrainConfig cfg = pm::train_config_from(kv);
        const pm::TrainResult r = pm::train(cfg, PM_SOURCE_DIR, !quiet, overwrite);
        std::printf("status %s joint_steps %lld episodes %lld updates %lld wall %.1fs "
                    "steps/s %.1f (excluding validation)\n",
                    r.status.c_str(), static_cast<long long>(r.joint_steps),
                    static_cast<long long>(r.episodes), static_cast<long long>(r.updates),
                    r.wall_seconds, r.steps_per_second);
        for (const auto& v : r.val)
            std::printf("val step %lld capture %.4f rmst %.3f\n",
                        static_cast<long long>(v.joint_step), v.capture_rate, v.rmst);
        return r.status == "OK" ? 0 : 3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "pm_train: %s\n", e.what());
        return 1;
    }
}
