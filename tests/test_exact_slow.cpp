// Vendored-size reproductions (CTest test pm_test_exact_slow, label 'slow'). These tests only run
// when PM_RUN_SLOW=1 (set by that CTest entry); otherwise they pass without doing anything.
#include "exact/exact.hpp"
#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "harness.hpp"
#include "sim/maze.hpp"
#include "test_exact_research.hpp"

#include <cstdio>
#include <string>

using namespace pm;
using pm::test::data_path;

namespace {

bool skip() {
    if (test::slow_enabled()) return false;
    std::fprintf(stderr, "  skipped (set PM_RUN_SLOW=1 or run ctest -L slow)\n");
    return true;
}

Maze load_map(const std::string& name) {
    return Maze::load(data_path("maps/" + name + ".txt"));
}

std::shared_ptr<const ForcedTable> golden_table(const Maze& m) {
    return load_or_build_forced_table(m, forced_table_golden_path(data_path("configs"), m), false);
}

} // namespace

PM_TEST(slow_tables_golden_and_table_d) {
    if (skip()) return;
    for (const char* name : {"vendored", "branch_a", "loops_b"}) {
        const Maze m = load_map(name);
        const auto t = golden_table(m); // throws on any golden mismatch
        const ForcedTable t1 = ForcedTable::build(m, 1);
        CHECK_EQ(t1.hash(), t->hash());
        const auto csv = test::read_csv(test::stage0_path("rgame_b_k2.csv"));
        const auto rows = csv.select({name});
        if (rows.empty()) {
            std::fprintf(stderr, "  %s: not in Table D (golden only), sweeps %d mean %.3f\n", name,
                         t->sweeps(), t->stats().mean_T);
            continue;
        }
        const auto& r = *rows[0];
        const ForcedTableStats& s = t->stats();
        CHECK_EQ(t->sweeps(), static_cast<int>(csv.num(r, "sweeps")));
        CHECK_EQ(s.valid_ordered, static_cast<long long>(csv.num(r, "prot_valid_ordered")));
        CHECK_EQ(s.forced, s.valid_ordered);
        CHECK_NEAR(s.mean_T, csv.num(r, "prot_mean_T"), 5.0001e-4);
        CHECK_EQ(s.median_T, static_cast<int>(csv.num(r, "prot_median_T")));
        CHECK_EQ(s.p90_T, static_cast<int>(csv.num(r, "prot_p90_T")));
        CHECK_EQ(s.max_T, static_cast<int>(csv.num(r, "prot_max_T")));
        std::fprintf(stderr, "  %s: sweeps %d mean %.3f median %d max %d (%.1fs)\n", name,
                     t->sweeps(), s.mean_T, s.median_T, s.max_T, t->build_seconds());
    }
}

// The research's samp500 column used research-numbered random starts on these maps, which are
// not our start files, so only the protocol-R means, minima and the default start are compared.
PM_TEST(slow_vendored_eval_all_pairs_and_ropt_reproduce_stage0) {
    if (skip()) return;
    const Maze m = load_map("vendored");
    const auto table = golden_table(m);
    ExactOptions opt;
    opt.H = 100;
    opt.threads = 4;
    // Every (P, G) pair of eval_k2.csv on vendored (ARCHITECTURE.md exact module, gate G1(i)).
    const auto ecsv = test::read_csv(test::stage0_path("eval_k2.csv"));
    for (const char* P : {"P3", "P5"})
        for (const char* G : {"G2", "G5"}) {
            const ValueCurves vc =
                evaluate_policy(m, make_pacman_model(P, m, table), make_ghost_model(G, m), opt);
            int checked = 0;
            for (const auto* r : ecsv.select({"vendored", P, G})) {
                const int h = static_cast<int>(ecsv.num(*r, "H"));
                if (h > opt.H) continue;
                CHECK_NEAR(vc.prot_mean[h], ecsv.num(*r, "V_prot_exact_mean"), 1e-9);
                CHECK_NEAR(vc.default_value[h], ecsv.num(*r, "V_default"), 1e-9);
                if (h == 100)
                    CHECK_NEAR(ValueCurves::rmst(vc.prot_mean, 100),
                               ecsv.num(*r, "rmst100_prot_exact"), 5.01e-5);
                checked++;
            }
            CHECK_EQ(checked, 2);
            std::fprintf(stderr, "  vendored eval %s vs %s: V50 %.9f V100 %.9f\n", P, G,
                         vc.prot_mean[50], vc.prot_mean[100]);
        }
    {
        const RoptResult r = solve_ropt(m, make_pacman_model("P5", m, table), opt);
        const auto csv = test::read_csv(test::stage0_path("ropt_k2.csv"));
        int checked = 0;
        for (const auto* row : csv.select({"vendored", "P5"})) {
            const int h = static_cast<int>(csv.num(*row, "H"));
            if (h > opt.H) continue;
            CHECK_NEAR(r.value.prot_mean[h], csv.num(*row, "V_prot_exact_mean"), 1e-9);
            CHECK_NEAR(r.value.prot_min[h], csv.num(*row, "V_prot_min"), 1e-9);
            CHECK_NEAR(r.value.default_value[h], csv.num(*row, "V_default"), 1e-9);
            CHECK(test::close_sci(1.0 - r.value.prot_min[h], csv.num(*row, "surv_prot_max")));
            CHECK(test::close_sci(r.surv_prot_mean[h], csv.num(*row, "surv_prot_mean")));
            CHECK_NEAR(r.frac_surv_gt0_unordered[h], csv.num(*row, "frac_prot_surv_gt0"), 5.01e-7);
            checked++;
        }
        CHECK_EQ(checked, 2);
        std::fprintf(stderr, "  vendored R-opt(P5): V50 %.9f V100 %.9f\n", r.value.prot_mean[50],
                     r.value.prot_mean[100]);
    }
}

PM_TEST(slow_branch_a_eval_all_pairs_and_ropt_reproduce_stage0) {
    if (skip()) return;
    const Maze m = load_map("branch_a");
    const auto table = golden_table(m);
    ExactOptions opt;
    opt.H = 150;
    opt.threads = 4;
    const auto ecsv = test::read_csv(test::stage0_path("eval_k2.csv"));
    for (const char* P : {"P3", "P5"})
        for (const char* G : {"G2", "G5"}) {
            const ValueCurves vc =
                evaluate_policy(m, make_pacman_model(P, m, table), make_ghost_model(G, m), opt);
            int checked = 0;
            for (const auto* r : ecsv.select({"branch_a", P, G})) {
                const int h = static_cast<int>(ecsv.num(*r, "H"));
                CHECK_NEAR(vc.prot_mean[h], ecsv.num(*r, "V_prot_exact_mean"), 1e-9);
                CHECK_NEAR(vc.default_value[h], ecsv.num(*r, "V_default"), 1e-9);
                if (h >= 100)
                    CHECK_NEAR(ValueCurves::rmst(vc.prot_mean, 100),
                               ecsv.num(*r, "rmst100_prot_exact"), 5.01e-5);
                if (h == 150)
                    CHECK_NEAR(ValueCurves::rmst(vc.prot_mean, 150),
                               ecsv.num(*r, "rmst150_prot_exact"), 5.01e-5);
                checked++;
            }
            CHECK_EQ(checked, 3);
        }
    const RoptResult r = solve_ropt(m, make_pacman_model("P5", m, table), opt);
    const auto rcsv = test::read_csv(test::stage0_path("ropt_k2.csv"));
    int checked = 0;
    for (const auto* row : rcsv.select({"branch_a", "P5"})) {
        const int h = static_cast<int>(rcsv.num(*row, "H"));
        CHECK_NEAR(r.value.prot_mean[h], rcsv.num(*row, "V_prot_exact_mean"), 1e-9);
        CHECK_NEAR(r.value.prot_min[h], rcsv.num(*row, "V_prot_min"), 1e-9);
        CHECK_NEAR(r.frac_surv_gt0_unordered[h], rcsv.num(*row, "frac_prot_surv_gt0"), 5.01e-7);
        checked++;
    }
    CHECK_EQ(checked, 3);
}
