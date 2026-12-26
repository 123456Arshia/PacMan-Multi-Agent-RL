// pm_imitate: gate G2, supervised imitation of the discounted optimum (src/rl/imitate.hpp).
//
//   pm_exact --map loops_a --mode disc --pacman P5 --H 100 --gamma 0.99 --store-h all
//            --disc-out disc_loops_a_P5.bin --out disc.csv
//   pm_imitate --labels disc_loops_a_P5.bin --config configs/g2_imitate.cfg
//              [--set key=value]... [--out-dir DIR] [--quiet]
//
// Prints the held-out in-set fraction, regret and the validation capture rate, and PASS/FAIL.
// Exit status 0 when the run completed (whatever the gate result), 1 on errors, 2 on usage.
#include "rl/imitate.hpp"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#ifndef PM_SOURCE_DIR
#define PM_SOURCE_DIR "."
#endif

int main(int argc, char** argv) {
    std::string labels, config;
    std::vector<std::string> overrides;
    bool quiet = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const bool has = i + 1 < argc;
        if (a == "--labels" && has)
            labels = argv[++i];
        else if (a == "--config" && has)
            config = argv[++i];
        else if (a == "--set" && has)
            overrides.push_back(argv[++i]);
        else if (a == "--out-dir" && has)
            overrides.push_back(std::string("out_dir=") + argv[++i]);
        else if (a == "--quiet")
            quiet = true;
        else {
            std::fprintf(stderr, "usage: pm_imitate --labels FILE --config FILE "
                                 "[--set key=value]... [--out-dir DIR] [--quiet]\n");
            return 2;
        }
    }
    if (labels.empty() || config.empty()) {
        std::fprintf(stderr, "usage: pm_imitate --labels FILE --config FILE\n");
        return 2;
    }
    try {
        pm::KeyValues kv = pm::load_key_values(pm::resolve_path(config, PM_SOURCE_DIR));
        pm::apply_overrides(kv, overrides);
        const pm::ImitateConfig cfg = pm::imitate_config_from(kv);
        const pm::ImitateResult r = pm::run_imitation(cfg, labels, PM_SOURCE_DIR, !quiet);
        const pm::ImitateEpoch& e = r.epochs.back();
        std::printf("G2 %s: held-out in-set %.4f (>= %.2f), regret %.5f, ghost acc %.4f; "
                    "validation capture %.4f (>= %.2f), rmst %.2f; canonical policy capture "
                    "%.4f (val %.4f); %lld train / %lld held-out states; %.0fs\n",
                    r.pass ? "PASS" : "FAIL", e.heldout_inset, cfg.pass_inset, e.heldout_regret,
                    e.heldout_ghost_acc, r.val.capture_rate, cfg.pass_capture, r.val.rmst,
                    r.canonical_capture, r.canonical_val_capture,
                    static_cast<long long>(r.train_states),
                    static_cast<long long>(r.heldout_states), r.wall_seconds);
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "pm_imitate: %s\n", ex.what());
        return 1;
    }
}
