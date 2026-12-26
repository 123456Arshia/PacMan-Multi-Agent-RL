// Exact evaluation, R-opt and the discounted optimum: reproduction of the stage0 CSVs on loops_a
// and an independent brute force (transitions through pm::step) on a tiny maze.
#include "exact/exact.hpp"
#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "exact/p5.hpp"
#include "harness.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/startset.hpp"
#include "test_exact_research.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

using namespace pm;
using pm::test::data_path;

namespace {

Maze load_map(const std::string& name) {
    return Maze::load(data_path("maps/" + name + ".txt"));
}

std::shared_ptr<const ForcedTable> golden_table(const Maze& m) {
    return load_or_build_forced_table(m, forced_table_golden_path(data_path("configs"), m), false);
}

// ---------------------------------------------------------------- tiny maze and brute force

// A 29-cell maze: a 6 x 8 ring with a middle link column and a one-cell dead end.
Maze tiny_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 1; c <= 8; c++) {
        g[1][c] = '.';
        g[6][c] = '.';
    }
    for (int r = 2; r <= 5; r++) {
        g[r][1] = '.';
        g[r][8] = '.';
        g[r][5] = '.';
    }
    g[7][3] = '.';
    g[1][1] = 'p';
    g[6][8] = 'G';
    g[6][7] = 'G';
    std::string text;
    for (const auto& row : g)
        text += row + "\n";
    return Maze::from_text(text, "tiny");
}

// Every non-terminal state of the maze as a start set (so per-start values are full tables).
StartSet all_states(const Maze& m) {
    StartSet ss;
    ss.map_name = m.name();
    ss.map_sha256 = m.file_sha256();
    ss.k = 2;
    int id = 0;
    for (int p = 0; p < m.n(); p++)
        for (int a = 0; a < m.n(); a++)
            for (int b = 0; b < m.n(); b++) {
                if (p == a || p == b) continue;
                State s;
                s.k = 2;
                s.pac = p;
                s.ghost[0] = a;
                s.ghost[1] = b;
                ss.ids.push_back(id++);
                ss.starts.push_back(s);
            }
    return ss;
}

using PacDist = std::array<double, 5>;

struct Brute {
    const Maze& m;
    int n;
    explicit Brute(const Maze& mz) : m(mz), n(mz.n()) {}
    size_t idx(const State& s) const {
        return (static_cast<size_t>(s.pac) * n + s.ghost[0]) * n + s.ghost[1];
    }
    size_t N() const { return static_cast<size_t>(n) * n * n; }
    static bool terminal(const State& s) { return s.pac == s.ghost[0] || s.pac == s.ghost[1]; }
    State state(size_t i) const {
        State s;
        s.k = 2;
        s.pac = static_cast<int>(i / (static_cast<size_t>(n) * n));
        s.ghost[0] = static_cast<int>(i / n % n);
        s.ghost[1] = static_cast<int>(i % n);
        return s;
    }
    // sum over Pac-Man actions of P * (captured ? cap : next(r.next)) for one joint ghost action.
    template <class F>
    double joint_value(const State& s, const PacDist& pd, int d0, int d1, double cap,
                       F next) const {
        const int ga[4] = {d0, d1, 0, 0};
        double v = 0;
        for (int d = 0; d < 5; d++) {
            if (pd[d] == 0) continue;
            const StepResult r = step(m, s, d, ga, 1000000);
            v += pd[d] * (r.captured ? cap : next(r.next));
        }
        return v;
    }
};

PacDist mixture(const Maze& m, const State& s, uint8_t support, double eta) {
    PacDist pd{};
    const uint8_t legal = pac_legal(m, s.pac);
    for (int d = 0; d < 5; d++) {
        if (!(legal >> d & 1)) continue;
        if (support >> d & 1) pd[d] += (1.0 - eta) / __builtin_popcount(support);
        pd[d] += eta / __builtin_popcount(legal);
    }
    return pd;
}

} // namespace

// ---------------------------------------------------------------- stage0 reproductions

PM_TEST(exact_eval_reproduces_stage0_loops_a) {
    const Maze m = load_map("loops_a");
    const auto table = golden_table(m);
    const StartSet val = StartSet::load(data_path("maps/starts/loops_a_val.txt"), m);
    const auto csv = test::read_csv(test::stage0_path("eval_k2.csv"));
    ExactOptions opt;
    opt.H = 150;
    opt.threads = 4;
    opt.starts = &val;
    int checked = 0;
    for (const char* P : {"P3", "P5"})
        for (const char* G : {"G2", "G5"}) {
            const ValueCurves vc =
                evaluate_policy(m, make_pacman_model(P, m, table), make_ghost_model(G, m), opt);
            const auto rows = csv.select({"loops_a", P, G});
            CHECK_EQ(rows.size(), size_t(3));
            for (const auto* r : rows) {
                const int h = static_cast<int>(csv.num(*r, "H"));
                CHECK_NEAR(vc.prot_mean[h], csv.num(*r, "V_prot_exact_mean"), 1e-9);
                CHECK_NEAR(vc.start_mean[h], csv.num(*r, "V_samp500_mean"), 1e-9);
                CHECK_NEAR(vc.default_value[h], csv.num(*r, "V_default"), 1e-9);
                for (int cap : {100, 150}) {
                    const double ref_e = csv.num(*r, "rmst" + std::to_string(cap) + "_prot_exact");
                    const double ref_s = csv.num(*r, "rmst" + std::to_string(cap) + "_samp500");
                    if (ref_e < 0) continue;
                    CHECK_NEAR(ValueCurves::rmst(vc.prot_mean, cap), ref_e, 5.01e-5);
                    CHECK_NEAR(ValueCurves::rmst(vc.start_mean, cap), ref_s, 5.01e-5);
                }
                checked++;
            }
            std::fprintf(stderr, "  %s vs %s: V100 prot %.9f val %.9f\n", P, G, vc.prot_mean[100],
                         vc.start_mean[100]);
        }
    CHECK_EQ(checked, 12);
}

PM_TEST(exact_ropt_reproduces_stage0_loops_a) {
    const Maze m = load_map("loops_a");
    const auto table = golden_table(m);
    const StartSet val = StartSet::load(data_path("maps/starts/loops_a_val.txt"), m);
    const auto csv = test::read_csv(test::stage0_path("ropt_k2.csv"));
    ExactOptions opt;
    opt.H = 150;
    opt.threads = 4;
    opt.starts = &val;
    int checked = 0;
    for (const char* P : {"P1", "P2", "P3", "P5"}) {
        const RoptResult r = solve_ropt(m, make_pacman_model(P, m, table), opt);
        const auto rows = csv.select({"loops_a", P});
        CHECK_EQ(rows.size(), size_t(3));
        for (const auto* row : rows) {
            const int h = static_cast<int>(csv.num(*row, "H"));
            CHECK_NEAR(r.value.prot_mean[h], csv.num(*row, "V_prot_exact_mean"), 1e-9);
            CHECK_NEAR(r.value.start_mean[h], csv.num(*row, "V_samp500_mean"), 1e-9);
            CHECK_NEAR(r.value.prot_min[h], csv.num(*row, "V_prot_min"), 1e-9);
            CHECK_NEAR(r.value.default_value[h], csv.num(*row, "V_default"), 1e-9);
            CHECK(test::close_sci(1.0 - r.value.prot_min[h], csv.num(*row, "surv_prot_max")));
            CHECK(test::close_sci(r.surv_prot_mean[h], csv.num(*row, "surv_prot_mean")));
            CHECK(test::close_sci(r.surv_start_mean[h], csv.num(*row, "surv_samp500_mean")));
            CHECK_NEAR(r.frac_surv_gt0_unordered[h], csv.num(*row, "frac_prot_surv_gt0"), 5.01e-7);
            checked++;
        }
    }
    CHECK_EQ(checked, 12);
}

// ---------------------------------------------------------------- brute force on a tiny maze

PM_TEST(exact_eval_matches_brute_force_tiny) {
    const Maze m = tiny_maze();
    REQUIRE(m.n() == 29);
    const auto table = std::make_shared<const ForcedTable>(ForcedTable::build(m, 2));
    const StartSet all = all_states(m);
    const int H = 12;
    struct Case {
        const char* pac;
        const char* ghosts;
    };
    for (const Case cs :
         {Case{"P3", "G2"}, Case{"P5eta:0.3", "G5:0.2"}, Case{"P1", "G4:0.5"}, Case{"P5", "G3"}}) {
        const PacmanModel pac = make_pacman_model(cs.pac, m, table);
        const GhostModel gm = make_ghost_model(cs.ghosts, m);
        ExactOptions opt;
        opt.H = H;
        opt.threads = 3;
        opt.starts = &all;
        const ValueCurves vc = evaluate_policy(m, pac, gm, opt);
        // Brute force with pm_sim distributions and pm::step.
        const Brute bf(m);
        std::vector<double> V(bf.N(), 0.0), NV(bf.N());
        for (size_t i = 0; i < bf.N(); i++)
            V[i] = Brute::terminal(bf.state(i)) ? 1.0 : 0.0;
        double maxdiff = 0;
        for (int h = 1; h <= H; h++) {
            for (size_t i = 0; i < bf.N(); i++) {
                const State s = bf.state(i);
                if (Brute::terminal(s)) {
                    NV[i] = 1.0;
                    continue;
                }
                const PacDist pd = mixture(m, s, pac.support(s), pac.eta);
                std::vector<JointProb> jd = gm.base(s);
                if (gm.eps > 0) jd = epsilon_distribution(jd, gm.eps, m, s);
                double v = 0;
                for (const JointProb& j : jd)
                    v += j.p * bf.joint_value(s, pd, joint_action(j.joint, 0),
                                              joint_action(j.joint, 1), 1.0,
                                              [&](const State& x) { return V[bf.idx(x)]; });
                NV[i] = v;
            }
            std::swap(V, NV);
            for (size_t k = 0; k < all.starts.size(); k++)
                maxdiff =
                    std::max(maxdiff, std::fabs(vc.start_values[h][k] - V[bf.idx(all.starts[k])]));
        }
        CHECK(maxdiff < 1e-12);
        CHECK(!vc.default_value.empty());
        std::fprintf(stderr, "  %s vs %s: max |exact - brute| = %.3g, V_H mean %.6f\n", cs.pac,
                     cs.ghosts, maxdiff, vc.start_mean[H]);
    }
}

PM_TEST(exact_ropt_and_disc_match_brute_force_tiny) {
    const Maze m = tiny_maze();
    const auto table = std::make_shared<const ForcedTable>(ForcedTable::build(m, 1));
    const StartSet all = all_states(m);
    const int H = 10;
    const auto dir = std::filesystem::temp_directory_path() /
                     ("pm_test_exact_disc_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    for (const char* spec : {"P1", "P5", "P5eta:0.2", "P3"}) {
        const PacmanModel pac = make_pacman_model(spec, m, table);
        ExactOptions opt;
        opt.H = H;
        opt.threads = 2;
        opt.starts = &all;
        const RoptResult ro = solve_ropt(m, pac, opt);
        for (double gamma : {1.0, 0.9}) {
            DiscOptions d;
            d.gamma = gamma;
            d.out_path = (dir / "disc.bin").string();
            d.pacman_spec = spec;
            const DiscResult dr = solve_discounted(m, pac, opt, d);
            const DiscFile f(d.out_path);
            CHECK(f.verify());
            CHECK_EQ(f.footer_sha256(), dr.file_sha256);
            CHECK_EQ(f.n(), m.n());
            CHECK_EQ(f.H(), H);
            CHECK_EQ(static_cast<int>(f.stored_h().size()), H);
            CHECK_EQ(f.header("pacman"), std::string(spec));

            const Brute bf(m);
            const size_t N = bf.N();
            // Brute force: R-opt value R, discounted value V and masks, and the capture
            // probability C and E[min(T, h)] M of the uniform-over-optimal-set policy.
            std::vector<double> R(N), V(N), C(N), M(N, 0.0), NR(N), NV(N), NC(N), NM(N);
            for (size_t i = 0; i < N; i++) {
                const double t = Brute::terminal(bf.state(i)) ? 1.0 : 0.0;
                R[i] = V[i] = C[i] = t;
            }
            double dR = 0, dV = 0, dC = 0, dM = 0;
            long mask_bad = 0;
            std::vector<double> fv;
            std::vector<uint16_t> fm;
            for (int h = 1; h <= H; h++) {
                std::vector<uint16_t> mask(N, 0);
                for (size_t i = 0; i < N; i++) {
                    const State s = bf.state(i);
                    if (Brute::terminal(s)) {
                        NR[i] = NV[i] = NC[i] = 1.0;
                        NM[i] = 0.0;
                        continue;
                    }
                    const PacDist pd = mixture(m, s, pac.support(s), pac.eta);
                    double best_r = -1, best_v = -1;
                    std::vector<std::array<double, 4>> q; // joint, v, c, m
                    for (int d0 = 0; d0 < 4; d0++) {
                        if (m.neighbor(s.ghost[0], d0) < 0) continue;
                        for (int d1 = 0; d1 < 4; d1++) {
                            if (m.neighbor(s.ghost[1], d1) < 0) continue;
                            const double r = bf.joint_value(
                                s, pd, d0, d1, 1.0, [&](const State& x) { return R[bf.idx(x)]; });
                            const double v =
                                bf.joint_value(s, pd, d0, d1, 1.0, [&](const State& x) {
                                    return gamma * V[bf.idx(x)];
                                });
                            const double c = bf.joint_value(
                                s, pd, d0, d1, 1.0, [&](const State& x) { return C[bf.idx(x)]; });
                            const double mm = bf.joint_value(
                                s, pd, d0, d1, 0.0, [&](const State& x) { return M[bf.idx(x)]; });
                            best_r = std::max(best_r, r);
                            best_v = std::max(best_v, v);
                            q.push_back({static_cast<double>(d0 + 4 * d1), v, c, mm});
                        }
                    }
                    double sc = 0, sm = 0;
                    int cnt = 0;
                    for (const auto& e : q)
                        if (e[1] >= best_v - 1e-9) {
                            mask[i] = static_cast<uint16_t>(mask[i] | (1u << int(e[0])));
                            sc += e[2];
                            sm += e[3];
                            cnt++;
                        }
                    NR[i] = best_r;
                    NV[i] = best_v;
                    NC[i] = sc / cnt;
                    NM[i] = 1.0 + sm / cnt;
                }
                std::swap(R, NR);
                std::swap(V, NV);
                std::swap(C, NC);
                std::swap(M, NM);
                f.read(h, &fv, &fm);
                for (size_t i = 0; i < N; i++) {
                    dV = std::max(dV, std::fabs(fv[i] - V[i]));
                    mask_bad += fm[i] != mask[i];
                }
                for (size_t k = 0; k < all.starts.size(); k++) {
                    const size_t i = bf.idx(all.starts[k]);
                    dR = std::max(dR, std::fabs(ro.value.start_values[h][k] - R[i]));
                    dV = std::max(dV, std::fabs(dr.value.start_values[h][k] - V[i]));
                    dC = std::max(dC, std::fabs(dr.capture.start_values[h][k] - C[i]));
                    dM = std::max(dM, std::fabs(dr.mean_min_T.start_values[h][k] - M[i]));
                }
                // With gamma = 1 the discounted optimum is R-opt, and so is its own capture
                // probability.
                if (gamma == 1.0)
                    for (size_t k = 0; k < all.starts.size(); k++) {
                        CHECK_NEAR(dr.value.start_values[h][k], ro.value.start_values[h][k], 1e-12);
                        CHECK_NEAR(dr.capture.start_values[h][k], ro.value.start_values[h][k],
                                   1e-8);
                    }
            }
            CHECK(dR < 1e-12);
            CHECK(dV < 1e-12);
            CHECK(dC < 1e-12);
            CHECK(dM < 1e-11);
            CHECK_EQ(mask_bad, 0L);
            std::fprintf(stderr,
                         "  %s gamma=%g: |dR| %.2g |dV| %.2g |dC| %.2g |dM| %.2g; V_H %.6f "
                         "C_H %.6f M_H %.4f\n",
                         spec, gamma, dR, dV, dC, dM, dr.value.start_mean[H],
                         dr.capture.start_mean[H], dr.mean_min_T.start_mean[H]);
        }
    }
    // Storing a subset of horizons, and corruption detection.
    {
        const PacmanModel pac = make_pacman_model("P5", m, table);
        ExactOptions opt;
        opt.H = 6;
        DiscOptions d;
        d.out_path = (dir / "disc_subset.bin").string();
        d.store_h = {2, 6};
        const DiscResult dr = solve_discounted(m, pac, opt, d);
        DiscFile f(d.out_path);
        CHECK(f.verify());
        CHECK(f.stored_h() == std::vector<int>({2, 6}));
        std::vector<uint16_t> mk;
        f.read(6, nullptr, &mk);
        CHECK_EQ(mk.size(), static_cast<size_t>(m.n()) * m.n() * m.n());
        bool threw = false;
        try {
            f.read(3, nullptr, &mk);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        {
            std::fstream raw(d.out_path, std::ios::in | std::ios::out | std::ios::binary);
            raw.seekp(4000);
            raw.put('\x7f');
        }
        CHECK(!DiscFile(d.out_path).verify());
        CHECK(!dr.file_sha256.empty());
    }
    std::filesystem::remove_all(dir);
}

PM_TEST(exact_results_independent_of_threads) {
    const Maze m = load_map("loops_a");
    const auto table = golden_table(m);
    const StartSet val = StartSet::load(data_path("maps/starts/loops_a_val.txt"), m);
    ExactOptions o1, o4;
    o1.H = o4.H = 8;
    o1.threads = 1;
    o4.threads = 4;
    o1.starts = o4.starts = &val;
    const PacmanModel pac = make_pacman_model("P5eta:0.1", m, table);
    const GhostModel gm = make_ghost_model("G5:0.1", m);
    const ValueCurves a = evaluate_policy(m, pac, gm, o1), b = evaluate_policy(m, pac, gm, o4);
    CHECK(a.prot_mean == b.prot_mean);
    CHECK(a.start_values == b.start_values);
    const RoptResult ra = solve_ropt(m, pac, o1), rb = solve_ropt(m, pac, o4);
    CHECK(ra.value.prot_mean == rb.value.prot_mean);
    CHECK(ra.value.start_values == rb.value.start_values);
    DiscOptions d;
    const DiscResult da = solve_discounted(m, pac, o1, d), db = solve_discounted(m, pac, o4, d);
    CHECK(da.value.prot_mean == db.value.prot_mean);
    CHECK(da.capture.start_values == db.capture.start_values);
    CHECK(da.mean_min_T.prot_mean == db.mean_min_T.prot_mean);
}

// The sampled policies (P5Policy with eta, EpsilonTeam) agree with the exact models: Monte
// Carlo capture rate within H over the validation starts vs the exact mean.
PM_TEST(exact_eval_agrees_with_simulation) {
    const Maze m = load_map("loops_a");
    const auto table = golden_table(m);
    const StartSet val = StartSet::load(data_path("maps/starts/loops_a_val.txt"), m);
    const int H = 100, seeds = 10;
    ExactOptions opt;
    opt.H = H;
    opt.threads = 4;
    opt.starts = &val;
    const ValueCurves vc = evaluate_policy(m, make_pacman_model("P5eta:0.1", m, table),
                                           make_ghost_model("G5:0.3", m), opt);
    auto pac = make_pacman("P5eta:0.1", m, table);
    auto team = make_ghost_team("G5:0.3");
    long caps = 0, n = 0;
    double var = 0;
    for (size_t i = 0; i < val.starts.size(); i++) {
        const double v = vc.start_values[H][i];
        var += seeds * v * (1 - v);
        for (int seed = 0; seed < seeds; seed++) {
            Stream rng(stream_key("eval-ties", seed, val.ids[i]));
            State s = val.starts[i];
            while (true) {
                const int pa = pac->act(m, s, rng);
                int ga[4] = {0, 0, 0, 0};
                team->act(m, s, rng, ga);
                const StepResult r = step(m, s, pa, ga, H);
                s = r.next;
                if (r.done) {
                    caps += r.captured;
                    break;
                }
            }
            n++;
        }
    }
    const double mc = static_cast<double>(caps) / n, se = std::sqrt(var) / n;
    std::fprintf(stderr, "  P5eta:0.1 vs G5:0.3: simulated %.4f, exact %.4f (se %.4f)\n", mc,
                 vc.start_mean[H], se);
    CHECK(std::fabs(mc - vc.start_mean[H]) < 4.5 * se);
}
