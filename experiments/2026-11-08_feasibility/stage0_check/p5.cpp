// wf3_check: P5 on vendored, k=2.
// P5 = memoryless Pac-Man maximising the k=2 R-game order-(b) forced capture time over its options:
//   value(o | p,a,b) = min over joint ghost replies (a',b') of [ 0 if capture(p,o,a,b,a',b') else T_b(o,a',b') ]
//   (T_b = order-(b) forced capture time; Pac-Man commits first, ghosts see it), choose argmax, ties uniform.
//   Self-check: max_o value(o) + 1 == T_b(p,a,b) for every non-terminal state.
// Modes:
//   ./p5 sim  out.csv        -- 500 episodes protocol R, G2 vs P3 / P5 (H=500 run, report capture by 100/150/200/500)
//   ./p5 eval out.csv        -- exact finite-horizon evaluation, G2 vs P3 / P5, H up to 200
//   ./p5 ropt out.csv        -- R-opt(P5): ghosts know P5, maximise P(capture within H), H up to 100
#define main sim_main
#include "sim.cpp"
#undef main

static const uint16_t INF16 = 0xFFFF;
static int n;
static inline size_t sid(int p, int a, int b) { return ((size_t)p * n + a) * n + b; }

vector<uint16_t> compute_Tb(const Map& M, int order) {
    size_t N = (size_t)n * n * n; vector<uint16_t> T(N, INF16);
    for (int t = 1;; t++) {
        long added = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+ : added)
        for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) { if (a == p) continue; for (int b = 0; b < n; b++) { if (b == p) continue;
            size_t s = sid(p, a, b); if (T[s] != INF16) continue;
            auto ok = [&](int o, int an, int bn) { return capt(p, o, a, an) || capt(p, o, b, bn) || T[sid(o, an, bn)] < t; };
            bool win;
            if (order == 1) { win = true; for (int o : M.po[p]) { bool ex = false; for (int an : M.gl[a]) { for (int bn : M.gl[b]) if (ok(o, an, bn)) { ex = true; break; } if (ex) break; } if (!ex) { win = false; break; } } }
            else { win = false; for (int an : M.gl[a]) { for (int bn : M.gl[b]) { bool all = true; for (int o : M.po[p]) if (!ok(o, an, bn)) { all = false; break; } if (all) { win = true; break; } } if (win) break; } }
            if (win) { T[s] = t; added++; } } }
        if (!added) break;
    }
    return T;
}

// P5 option values at state
static inline void p5_vals(const Map& M, const vector<uint16_t>& T, int p, int a, int b, int* val) {
    const auto& O = M.po[p];
    for (size_t i = 0; i < O.size(); i++) { int o = O[i], v = INT_MAX;
        for (int an : M.gl[a]) for (int bn : M.gl[b]) { int x = (capt(p, o, a, an) || capt(p, o, b, bn)) ? 0 : (int)T[sid(o, an, bn)]; v = min(v, x); }
        val[i] = v; }
}

vector<uint8_t> masks_for(const Map& M, int P, const vector<uint16_t>& Tb) {
    size_t N = (size_t)n * n * n; vector<uint8_t> mk(N, 0);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) { if (a == p) continue; for (int b = 0; b < n; b++) { if (b == p) continue;
        size_t s = sid(p, a, b);
        if (P == 3) { int gg[2] = {a, b}; mk[s] = pac_mask(3, M, p, gg, 2); }
        else { int val[5]; p5_vals(M, Tb, p, a, b, val); int best = INT_MIN; unsigned m = 0;
            for (size_t i = 0; i < M.po[p].size(); i++) { if (val[i] > best) { best = val[i]; m = 1u << i; } else if (val[i] == best) m |= 1u << i; }
            mk[s] = m; } } }
    return mk;
}

int main(int argc, char** argv) {
    string mode = argv[1];
    auto maps = load_all(); const Map& M = maps[1];
    if (M.name != "vendored") { fprintf(stderr, "map order\n"); return 1; }
    n = M.n; printf("vendored n=%d\n", n);
    auto T0 = chrono::steady_clock::now();
    vector<uint16_t> Tb = compute_Tb(M, 1);
    // stats over protocol-R ordered starts
    {
        long rs = 0, inf = 0; double sm = 0; int mx = 0;
        for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) if (M.d(p, a) >= 8) for (int b = 0; b < n; b++) if (M.d(p, b) >= 8) { rs++; uint16_t v = Tb[sid(p, a, b)]; if (v == INF16) inf++; else { sm += v; mx = max(mx, (int)v); } }
        printf("Tb: R-starts=%ld nonforcing=%ld mean=%.4f max=%d default=%d (%.1fs)\n", rs, inf, sm / max(1L, rs - inf), mx, Tb[sid(M.pstart, M.gstart[0], M.gstart[1])], chrono::duration<double>(chrono::steady_clock::now() - T0).count());
        // Bellman self-check
        long bad = 0, nonterm = 0;
        for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) { if (a == p) continue; for (int b = 0; b < n; b++) { if (b == p) continue; nonterm++;
            int val[5]; p5_vals(M, Tb, p, a, b, val); int best = INT_MIN; for (size_t i = 0; i < M.po[p].size(); i++) best = max(best, val[i]);
            if (best + 1 != Tb[sid(p, a, b)]) bad++; } }
        printf("Bellman check: nonterminal=%ld mismatches=%ld\n", nonterm, bad);
        // tie statistics of P5 over all nonterminal states
        fflush(stdout);
    }
    if (mode == "sim") {
        FILE* f = fopen(argv[2], "w");
        fprintf(f, "policy,eps,cap_le100,cap_le150,cap_le200,cap_le500,mean_T_capped500,median_T_cap\n");
        for (int P : {3, 5}) {
            long c100 = 0, c150 = 0, c200 = 0, c500 = 0; double sumT = 0; vector<int> times; long ties = 0, steps = 0;
            for (int e = 0; e < 500; e++) {
                RNG rng(e); int p, g[4], gn[4]; sample_start(M, 2, 0, rng, p, g); int T = 0;
                for (int t = 1; t <= 500; t++) {
                    int pn;
                    if (P == 3) pn = pac_act(3, M, p, g, 2, rng);
                    else { int val[5]; p5_vals(M, Tb, p, g[0], g[1], val); const auto& O = M.po[p]; int best = INT_MIN, cnt = 0; pn = p;
                        for (size_t i = 0; i < O.size(); i++) { if (val[i] > best) { best = val[i]; cnt = 1; pn = O[i]; } else if (val[i] == best) { cnt++; if (rint(rng, cnt) == 0) pn = O[i]; } }
                        steps++; if (cnt > 1) ties++; }
                    ghost_act(2, M, p, g, 2, rng, gn);
                    bool cap = capt(p, pn, g[0], gn[0]) || capt(p, pn, g[1], gn[1]);
                    p = pn; g[0] = gn[0]; g[1] = gn[1];
                    if (cap) { T = t; break; }
                }
                if (T) { times.push_back(T); if (T <= 100) c100++; if (T <= 150) c150++; if (T <= 200) c200++; c500++; sumT += T; } else sumT += 500;
            }
            sort(times.begin(), times.end()); double med = times.empty() ? -1 : (times.size() % 2 ? times[times.size() / 2] : 0.5 * (times[times.size() / 2 - 1] + times[times.size() / 2]));
            fprintf(f, "P%d,500,%ld,%ld,%ld,%ld,%.3f,%.1f\n", P, c100, c150, c200, c500, sumT / 500, med);
            printf("G2 vs P%d: cap<=100 %ld/500  cap<=150 %ld/500  cap<=200 %ld/500  cap<=500 %ld/500  rmst500 %.3f median_cap %.1f", P, c100, c150, c200, c500, sumT / 500, med);
            if (P == 5) printf("  P5 tie-steps %ld/%ld", ties, steps);
            printf("\n"); fflush(stdout);
        }
        fclose(f); return 0;
    }
    if (mode == "eval") {
        FILE* f = fopen(argv[2], "w");
        fprintf(f, "policy,H,exact_mean_allR_ordered,exact_mean_500seeds,min_allR,max_allR,frac_allR_ge_0.999\n");
        // ghost argsets for G2: per (g, p)
        vector<uint8_t> ag((size_t)n * n); for (int g = 0; g < n; g++) for (int p = 0; p < n; p++) ag[(size_t)g * n + p] = argset(M, g, p, 0);
        vector<array<int,3>> seeds; for (int e = 0; e < 500; e++) { RNG rng(e); int p, g[4]; sample_start(M, 2, 0, rng, p, g); seeds.push_back({p, g[0], g[1]}); }
        size_t N = (size_t)n * n * n;
        for (int P : {3, 5}) {
            auto mk = masks_for(M, P, Tb);
            vector<double> V(N, 0.0), NV(N, 0.0);
            for (int h = 1; h <= 200; h++) {
                #pragma omp parallel for schedule(dynamic, 1)
                for (int p = 0; p < n; p++) { const auto& O = M.po[p];
                    for (int a = 0; a < n; a++) { if (a == p) continue; unsigned ma = ag[(size_t)a * n + p]; const auto& LA = M.gl[a]; double ia = 1.0 / __builtin_popcount(ma);
                        for (int b = 0; b < n; b++) { if (b == p) continue; size_t s = sid(p, a, b);
                            unsigned mb = ag[(size_t)b * n + p]; const auto& LB = M.gl[b]; double ib = 1.0 / __builtin_popcount(mb);
                            unsigned m = mk[s]; double ip = 1.0 / __builtin_popcount(m); double v = 0;
                            for (size_t i = 0; i < O.size(); i++) if (m >> i & 1) { int o = O[i];
                                for (size_t x = 0; x < LA.size(); x++) if (ma >> x & 1) { int an = LA[x];
                                    for (size_t y = 0; y < LB.size(); y++) if (mb >> y & 1) { int bn = LB[y];
                                        v += (capt(p, o, a, an) || capt(p, o, b, bn)) ? 1.0 : V[sid(o, an, bn)]; } } }
                            NV[s] = v * ip * ia * ib; } } }
                swap(V, NV);
                if (h == 50 || h == 100 || h == 150 || h == 200) {
                    double sm = 0, mn = 2, mx = -1; long cnt = 0, hi = 0;
                    for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) if (M.d(p, a) >= 8) for (int b = 0; b < n; b++) if (M.d(p, b) >= 8) { double v = V[sid(p, a, b)]; sm += v; cnt++; mn = min(mn, v); mx = max(mx, v); if (v >= 0.999) hi++; }
                    double s5 = 0; for (auto& s : seeds) s5 += V[sid(s[0], s[1], s[2])];
                    fprintf(f, "P%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", P, h, sm / cnt, s5 / 500, mn, mx, (double)hi / cnt); fflush(f);
                    printf("eval G2 vs P%d H=%d: exact R-mean %.6f (n=%ld)  500-seed mean %.6f  min %.6f max %.6f  (%.0fs)\n", P, h, sm / cnt, cnt, s5 / 500, mn, mx, chrono::duration<double>(chrono::steady_clock::now() - T0).count()); fflush(stdout);
                }
            }
        }
        fclose(f); return 0;
    }
    if (mode == "ropt") {
        FILE* f = fopen(argv[2], "w");
        fprintf(f, "policy,H,ropt_exact_mean_allR_ordered,ropt_mean_500seeds,min_allR,frac_allR_eq1\n");
        vector<array<int,3>> seeds; for (int e = 0; e < 500; e++) { RNG rng(e); int p, g[4]; sample_start(M, 2, 0, rng, p, g); seeds.push_back({p, g[0], g[1]}); }
        size_t N = (size_t)n * n * n;
        vector<int> Ps; for (int i = 3; i < argc; i++) Ps.push_back(atoi(argv[i])); if (Ps.empty()) Ps = {5};
        for (int P : Ps) {
            auto mk = masks_for(M, P, Tb);
            vector<double> V(N, 0.0), NV(N, 0.0);
            for (int h = 1; h <= 100; h++) {
                #pragma omp parallel for schedule(dynamic, 1)
                for (int p = 0; p < n; p++) { const auto& O = M.po[p];
                    for (int a = 0; a < n; a++) { if (a == p) continue;
                        for (int b = 0; b < n; b++) { if (b == p) continue; size_t s = sid(p, a, b);
                            unsigned m = mk[s]; double ip = 1.0 / __builtin_popcount(m); double best = 0; bool done = false;
                            for (int an : M.gl[a]) { for (int bn : M.gl[b]) { double v = 0;
                                    for (size_t i = 0; i < O.size(); i++) if (m >> i & 1) { int o = O[i]; v += (capt(p, o, a, an) || capt(p, o, b, bn)) ? 1.0 : V[sid(o, an, bn)]; }
                                    v *= ip; if (v > best) best = v; if (best >= 1.0) { done = true; break; } }
                                if (done) break; }
                            NV[s] = best; } } }
                swap(V, NV);
                if (h % 10 == 0 || (h >= 70 && h <= 80)) {
                    double sm = 0, mn = 2; long cnt = 0, one = 0;
                    for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) if (M.d(p, a) >= 8) for (int b = 0; b < n; b++) if (M.d(p, b) >= 8) { double v = V[sid(p, a, b)]; sm += v; cnt++; mn = min(mn, v); if (v >= 1.0 - 1e-12) one++; }
                    double s5 = 0; for (auto& s : seeds) s5 += V[sid(s[0], s[1], s[2])];
                    fprintf(f, "P%d,%d,%.6f,%.6f,%.6f,%.6f\n", P, h, sm / cnt, s5 / 500, mn, (double)one / cnt); fflush(f);
                    printf("ropt P%d H=%d: exact R-mean %.6f  500-seed %.6f  min %.6f  frac==1 %.6f (%.0fs)\n", P, h, sm / cnt, s5 / 500, mn, (double)one / cnt, chrono::duration<double>(chrono::steady_clock::now() - T0).count()); fflush(stdout);
                }
            }
        }
        fclose(f); return 0;
    }
    return 0;
}
