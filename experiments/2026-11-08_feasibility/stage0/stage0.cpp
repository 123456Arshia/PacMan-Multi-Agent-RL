// wf3_stage0: P5 minimax-evader, G5 voronoi-chase, simulation matrix, exact R-opt(P3/P5) k=2,
// order-(b) forced-time distribution, exact policy evaluation (G2/G5 vs P3/P5).
// Reuses wf2_heur/sim.cpp verbatim (copied here) for the contract, P0-P4, G0-G4, protocol R.
// Build: g++ -std=c++20 -O2 -march=native -fopenmp stage0.cpp -o stage0
#define main sim_main
#include "sim.cpp"
#undef main

static const string OUT = "/tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf3_stage0/";

vector<Map> load5() {
    return { load("vendored", "F-vendored", "train"), load("loops_a", "F-loops", "train"), load("arena_pillars", "F-debug", "debug"),
             load("choke_rooms", "F-chokepoints", "test-heldout-family"), load("branch_a", "F-branch", "train") };
}

// ------------------------------------------------------------ order-(b) R-game table, k=2 (copied logic from wf2_heur/rgame.cpp)
struct Win {
    int n = 0; vector<uint16_t> w; int sweeps = 0; double secs = 0;
    inline size_t id(int p, int a, int b) const { if (a > b) swap(a, b); return ((size_t)p * n + a) * n + b; }
    inline int at(int p, int a, int b) const { return w[id(p, a, b)]; }
};
Win compute_win_b(const Map& M) {
    Win W; int n = M.n; W.n = n; auto T0 = chrono::steady_clock::now();
    size_t N = (size_t)n * n * n; W.w.assign(N, 0); int t = 0; long ch = 1;
    auto& win = W.w;
    while (ch) { t++; ch = 0;
        #pragma omp parallel for schedule(dynamic, 1) reduction(+ : ch)
        for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) for (int b = a; b < n; b++) {
            if (p == a || p == b) continue; size_t s = ((size_t)p * n + a) * n + b; if (win[s]) continue;
            auto okj = [&](int o, int an, int bn) { if (capt(p, o, a, an) || capt(p, o, b, bn)) return true; uint16_t w = win[W.id(o, an, bn)]; return w != 0 && w < t; };
            bool good = true;
            for (int o : M.po[p]) { bool any = false; for (int an : M.gl[a]) { for (int bn : M.gl[b]) if (okj(o, an, bn)) { any = true; break; } if (any) break; } if (!any) { good = false; break; } }
            if (good) { win[s] = t; ch++; } }
    }
    W.sweeps = t - 1; W.secs = chrono::duration<double>(chrono::steady_clock::now() - T0).count();
    return W;
}

// ------------------------------------------------------------ P5
static const int TINF = 1 << 20;
// guaranteed forced capture time if Pac-Man takes option o (ghosts best-respond seeing o): min over joint replies
static inline int p5_T(const Map& M, const Win& W, int p, const int* g, int o) {
    int T = TINF;
    for (int an : M.gl[g[0]]) for (int bn : M.gl[g[1]]) {
        int v; if (capt(p, o, g[0], an) || capt(p, o, g[1], bn)) v = 1; else { int w = W.at(o, an, bn); v = w ? 1 + w : TINF; }
        if (v < T) T = v; if (T == 1) return 1; }
    return T;
}
static inline long long p5_key(const Map& M, const Win& W, int p, const int* g, int o) {
    int T = p5_T(M, W, p, g, o);
    long long sec = 0; if (T == TINF) sec = min(M.d(o, g[0]), M.d(o, g[1]));
    return (long long)T * 1024 + sec;
}
unsigned p5_mask(const Map& M, const Win& W, int p, const int* g) {
    const auto& O = M.po[p]; long long best = LLONG_MIN; unsigned mask = 0;
    for (int i = 0; i < (int)O.size(); i++) { long long kx = p5_key(M, W, p, g, O[i]);
        if (kx > best) { best = kx; mask = 1u << i; } else if (kx == best) mask |= 1u << i; }
    return mask;
}
int p5_act(const Map& M, const Win& W, int p, const int* g, RNG& rng) {
    const auto& O = M.po[p]; long long best = LLONG_MIN; int cnt = 0, choice = p;
    for (int i = 0; i < (int)O.size(); i++) { long long kx = p5_key(M, W, p, g, O[i]);
        if (kx > best) { best = kx; cnt = 1; choice = O[i]; } else if (kx == best) { cnt++; if (rint(rng, cnt) == 0) choice = O[i]; } }
    return choice;
}

// ------------------------------------------------------------ G5
// |S|: number of cells c with d(p,c) < min_j d(x_j,c) for ghost cells x (Pac-Man's strict Voronoi region)
static inline int vor(const Map& M, int p, const int* x, int k) {
    alignas(32) uint8_t mm[512]; memcpy(mm, M.row(x[0]), M.S); for (int j = 1; j < k; j++) vmin(mm, mm, M.row(x[j]), M.S);
    return count_lt(M.row(p), mm, M.S);
}
// enumerate joint moves of ghosts in idx list (others), others fixed in x; minimise (|S|, sum_{j in idx} d(x_j,p)), uniform ties (reservoir)
struct OthCtx { const Map* M; int p, k; const int* g; int* x; vector<int> idx; RNG* rng; int bestS, bestSum, cnt; int best[4]; };
void oth_rec(OthCtx& X, int q, int sumd) {
    const Map& M = *X.M;
    if (q == (int)X.idx.size()) {
        int s = vor(M, X.p, X.x, X.k);
        if (s < X.bestS || (s == X.bestS && sumd < X.bestSum)) { X.bestS = s; X.bestSum = sumd; X.cnt = 1; memcpy(X.best, X.x, sizeof(int) * X.k); }
        else if (s == X.bestS && sumd == X.bestSum) { X.cnt++; if (rint(*X.rng, X.cnt) == 0) memcpy(X.best, X.x, sizeof(int) * X.k); }
        return; }
    int j = X.idx[q];
    for (int gm : M.gl[X.g[j]]) { X.x[j] = gm; oth_rec(X, q + 1, sumd + M.d(gm, X.p)); }
}
// returns 1 if fallback branch used
int g5_act(const Map& M, int p, const int* g, int k, RNG& rng, int* gn) {
    G3Ctx X; X.M = &M; X.p = p; X.k = k; X.g = g; X.rng = &rng; X.bestS = INT_MAX; X.bestSum = INT_MAX; X.cnt = 0;
    g3_rec(X, 0, nullptr, 0);
    int Scur = vor(M, p, g, k);
    if (X.bestS < Scur) { for (int j = 0; j < k; j++) gn[j] = X.best[j]; return 0; }
    int is = 0; for (int j = 1; j < k; j++) if (M.d(g[j], p) < M.d(g[is], p)) is = j;
    int x[4]; x[is] = greedy_step(M, g[is], p, 0, rng);
    OthCtx Y; Y.M = &M; Y.p = p; Y.k = k; Y.g = g; Y.x = x; Y.rng = &rng; Y.bestS = INT_MAX; Y.bestSum = INT_MAX; Y.cnt = 0;
    for (int j = 0; j < k; j++) if (j != is) Y.idx.push_back(j);
    oth_rec(Y, 0, 0);
    for (int j = 0; j < k; j++) gn[j] = Y.best[j];
    return 1;
}
// exact G5 distribution, k=2, written independently with the scalar Voronoi count (g3_score_scalar) -- used for tests
struct JW { int a, b; double w; };
vector<JW> g5_dist_scalar(const Map& M, int p, const int* g) {
    vector<JW> out; int bs = INT_MAX, bsum = INT_MAX; vector<pair<int,int>> tie;
    for (int an : M.gl[g[0]]) for (int bn : M.gl[g[1]]) { int x[2] = {an, bn}; auto sc = g3_score_scalar(M, p, x, 2);
        if (sc.first < bs || (sc.first == bs && sc.second < bsum)) { bs = sc.first; bsum = sc.second; tie.clear(); }
        if (sc.first == bs && sc.second == bsum) tie.push_back({an, bn}); }
    int Scur = g3_score_scalar(M, p, g, 2).first;
    if (bs < Scur) { for (auto [a, b] : tie) out.push_back({a, b, 1.0 / tie.size()}); return out; }
    int is = (M.d(g[1], p) < M.d(g[0], p)) ? 1 : 0, ot = 1 - is;
    int bd = INT_MAX; vector<int> A; for (int m : M.gl[g[is]]) { int d = M.d(m, p); if (d < bd) { bd = d; A.clear(); } if (d == bd) A.push_back(m); }
    for (int m : A) { int s2 = INT_MAX, d2 = INT_MAX; vector<int> B;
        for (int xm : M.gl[g[ot]]) { int x[2]; x[is] = m; x[ot] = xm; int s = g3_score_scalar(M, p, x, 2).first, d = M.d(xm, p);
            if (s < s2 || (s == s2 && d < d2)) { s2 = s; d2 = d; B.clear(); } if (s == s2 && d == d2) B.push_back(xm); }
        for (int xm : B) { JW e; if (is == 0) { e.a = m; e.b = xm; } else { e.a = xm; e.b = m; } e.w = 1.0 / A.size() / B.size(); out.push_back(e); } }
    return out;
}
// fast (AVX) exact distribution used in the evaluator; returns number of entries written into out (max 16)
int g5_dist_fast(const Map& M, int p, const int* g, JW* out) {
    const auto& L0 = M.gl[g[0]]; const auto& L1 = M.gl[g[1]];
    int sv[4][4], bs = INT_MAX, bsum = INT_MAX;
    for (int i = 0; i < (int)L0.size(); i++) for (int j = 0; j < (int)L1.size(); j++) { int x[2] = {L0[i], L1[j]}; sv[i][j] = vor(M, p, x, 2);
        int sd = M.d(L0[i], p) + M.d(L1[j], p); if (sv[i][j] < bs || (sv[i][j] == bs && sd < bsum)) { bs = sv[i][j]; bsum = sd; } }
    int Scur = vor(M, p, g, 2), m = 0;
    if (bs < Scur) { for (int i = 0; i < (int)L0.size(); i++) for (int j = 0; j < (int)L1.size(); j++) if (sv[i][j] == bs && M.d(L0[i], p) + M.d(L1[j], p) == bsum) out[m++] = {L0[i], L1[j], 1.0};
        for (int q = 0; q < m; q++) out[q].w = 1.0 / m; return m; }
    int is = (M.d(g[1], p) < M.d(g[0], p)) ? 1 : 0;
    const auto& Li = is ? L1 : L0; const auto& Lo = is ? L0 : L1;
    int bd = INT_MAX, na = 0; for (int x : Li) bd = min(bd, M.d(x, p)); for (int x : Li) if (M.d(x, p) == bd) na++;
    for (int ii = 0; ii < (int)Li.size(); ii++) { if (M.d(Li[ii], p) != bd) continue;
        int s2 = INT_MAX, d2 = INT_MAX;
        for (int oo = 0; oo < (int)Lo.size(); oo++) { int s = is ? sv[oo][ii] : sv[ii][oo], d = M.d(Lo[oo], p); if (s < s2 || (s == s2 && d < d2)) { s2 = s; d2 = d; } }
        int st = m;
        for (int oo = 0; oo < (int)Lo.size(); oo++) { int s = is ? sv[oo][ii] : sv[ii][oo], d = M.d(Lo[oo], p); if (s == s2 && d == d2) { if (is) out[m++] = {Lo[oo], Li[ii], 0}; else out[m++] = {Li[ii], Lo[oo], 0}; } }
        for (int q = st; q < m; q++) out[q].w = 1.0 / na / (m - st); }
    return m;
}
int g2_dist(const Map& M, int p, const int* g, JW* out) {
    int A[2][4], na[2];
    for (int j = 0; j < 2; j++) { int bd = INT_MAX; na[j] = 0; for (int x : M.gl[g[j]]) bd = min(bd, M.d(x, p)); for (int x : M.gl[g[j]]) if (M.d(x, p) == bd) A[j][na[j]++] = x; }
    int m = 0; for (int i = 0; i < na[0]; i++) for (int j = 0; j < na[1]; j++) out[m++] = {A[0][i], A[1][j], 1.0 / (na[0] * na[1])};
    return m;
}

// ------------------------------------------------------------ episode runner
struct EpOut { int T; uint64_t h; int steps; int neq, disj, fb; };
EpOut run_ep(const Map& M, const Win* W, int k, int P, int G, int seed) {
    RNG rng(seed); int p, g[4], gn[4]; sample_start(M, k, 0, rng, p, g);
    EpOut r{0, 1469598103934665603ULL, 0, 0, 0, 0};
    auto mix = [&](uint64_t v) { r.h ^= v + 0x9e3779b97f4a7c15ULL + (r.h << 6) + (r.h >> 2); r.h *= 1099511628211ULL; };
    mix(p); for (int j = 0; j < k; j++) mix(g[j] + 1000 * (j + 1));
    for (int t = 1; t <= H; t++) {
        if (k == 2 && W) { unsigned m3 = pac_mask(3, M, p, g, 2), m5 = p5_mask(M, *W, p, g); r.neq += (m3 != m5); r.disj += !(m3 & m5); }
        int pn = (P == 5) ? p5_act(M, *W, p, g, rng) : pac_act(P, M, p, g, k, rng);
        if (G == 5) r.fb += g5_act(M, p, g, k, rng, gn); else ghost_act(G, M, p, g, k, rng, gn);
        r.steps++;
        bool cap = false; for (int j = 0; j < k; j++) if (capt(p, pn, g[j], gn[j])) cap = true;
        p = pn; for (int j = 0; j < k; j++) g[j] = gn[j];
        mix(p); for (int j = 0; j < k; j++) mix(g[j] + 1000 * (j + 1));
        if (cap) { r.T = t; break; }
    }
    return r;
}

// ------------------------------------------------------------ exact solvers
struct ProtStats { double exact_mean, samp_mean; };
// protocol-R exact mean (uniform over ordered valid tuples) and mean over the 500 sim.cpp starts, of a function f(p,a,b)
template <class F> ProtStats prot_mean(const Map& M, F f) {
    int n = M.n; double s = 0; long cnt = 0;
    #pragma omp parallel for reduction(+ : s, cnt) schedule(dynamic, 1)
    for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) if (M.d(p, a) >= 8) for (int b = 0; b < n; b++) if (M.d(p, b) >= 8) { s += f(p, a, b); cnt++; }
    double ss = 0; for (int e = 0; e < 500; e++) { RNG rng(e); int p, g[4]; sample_start(M, 2, 0, rng, p, g); ss += f(p, g[0], g[1]); }
    return {s / cnt, ss / 500};
}

static void hwm(const char* tag) { ifstream f("/proc/self/status"); string l; while (getline(f, l)) if (l.rfind("VmHWM", 0) == 0) fprintf(stderr, "%s %s\n", tag, l.c_str()); }
int main(int argc, char** argv) {
    string mode = argc > 1 ? argv[1] : "test";
    omp_set_num_threads(4);
    auto maps = load5();
    if (mode == "test") {
        // 1) G5 fast exact distribution vs independent scalar distribution; sim choice in support; empirical frequency check
        RNG rng(7); long bad = 0, tests = 0, bad_sup = 0; double maxdev = 0;
        for (auto& M : maps) for (int it = 0; it < 3000; it++) { int p = rint(rng, M.n), g[2]; for (int j = 0; j < 2; j++) g[j] = rint(rng, M.n);
            if (it % 3 == 0) g[0] = M.gl[p][rint(rng, M.gl[p].size())];
            auto A = g5_dist_scalar(M, p, g); JW B[16]; int nb = g5_dist_fast(M, p, g, B);
            map<pair<int,int>, double> ma, mb; for (auto& e : A) ma[{e.a, e.b}] += e.w; for (int q = 0; q < nb; q++) mb[{B[q].a, B[q].b}] += B[q].w;
            tests++; bool ok = ma.size() == mb.size(); if (ok) for (auto& [kk, v] : ma) if (!mb.count(kk) || fabs(mb[kk] - v) > 1e-12) ok = false; if (!ok) bad++;
            if (it % 10 == 0) { map<pair<int,int>, int> cnt; int NS = 4000; for (int s = 0; s < NS; s++) { int gn[4]; g5_act(M, p, g, 2, rng, gn); cnt[{gn[0], gn[1]}]++; }
                for (auto& [kk, c] : cnt) if (!ma.count(kk)) bad_sup++; for (auto& [kk, v] : ma) maxdev = max(maxdev, fabs((cnt.count(kk) ? cnt[kk] : 0) / (double)NS - v)); }
        }
        printf("G5 dist tests=%ld fast-vs-scalar mismatches=%ld sim-outside-support=%ld max|empirical-exact| (4000 draws)=%.4f\n", tests, bad, bad_sup, maxdev);
        // 2) G2 dist vs sim support
        // 3) win table: max_o T(o) == win[s] on all states, and protocol stats
        for (int mi : {1, 0}) { auto& M = maps[mi]; auto W = compute_win_b(M); long bad2 = 0, cnt = 0;
            for (int p = 0; p < M.n; p++) for (int a = 0; a < M.n; a++) for (int b = 0; b < M.n; b++) { if (p == a || p == b) continue; int g[2] = {a, b};
                int mx = 0; for (int o : M.po[p]) mx = max(mx, p5_T(M, W, p, g, o)); cnt++; if (mx != W.at(p, a, b)) bad2++; }
            printf("%s win sweeps=%d %.1fs  states=%ld  max_o T(o) != win: %ld\n", M.name.c_str(), W.sweeps, W.secs, cnt, bad2); }
        return 0;
    }
    if (mode == "sim") {
        // per-episode output
        vector<Win> W(maps.size());
        for (size_t mi = 0; mi < maps.size(); mi++) { W[mi] = compute_win_b(maps[mi]); fprintf(stderr, "win %s sweeps=%d %.1fs\n", maps[mi].name.c_str(), W[mi].sweeps, W[mi].secs); }
        struct C { int mi, k, P, G; }; vector<C> cf;
        for (int mi = 0; mi < 5; mi++) { for (int G = 0; G <= 5; G++) for (int P : {1, 2, 3, 5}) cf.push_back({mi, 2, P, G});
            for (int k : {3, 4}) for (int G : {2, 3, 4, 5}) for (int P : {2, 3}) cf.push_back({mi, k, P, G}); }
        vector<vector<EpOut>> res(cf.size(), vector<EpOut>(500));
        auto T0 = chrono::steady_clock::now();
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < (int)cf.size() * 500; i++) { int c = i / 500, e = i % 500; res[c][e] = run_ep(maps[cf[c].mi], cf[c].k == 2 ? &W[cf[c].mi] : nullptr, cf[c].k, cf[c].P, cf[c].G, e); }
        fprintf(stderr, "sim %.1fs\n", chrono::duration<double>(chrono::steady_clock::now() - T0).count());
        FILE* f = fopen((OUT + "episodes.csv").c_str(), "w");
        fprintf(f, "map,k,P,G,seed,T,steps,traj_hash,p3p5_mask_neq_steps,p3p5_mask_disjoint_steps,g5_fallback_steps\n");
        for (size_t c = 0; c < cf.size(); c++) for (int e = 0; e < 500; e++) { auto& r = res[c][e];
            fprintf(f, "%s,%d,P%d,G%d,%d,%d,%d,%016llx,%d,%d,%d\n", maps[cf[c].mi].name.c_str(), cf[c].k, cf[c].P, cf[c].G, e, r.T, r.steps, (unsigned long long)r.h, r.neq, r.disj, r.fb); }
        fclose(f);
        return 0;
    }
    if (mode == "rgame") {
        FILE* f = fopen((OUT + "rgame_b_k2.csv").c_str(), "w");
        fprintf(f, "map,n,table_entries,table_bytes,sweeps,seconds,prot_valid_ordered,prot_frac_forced,prot_mean_T,prot_median_T,prot_p90_T,prot_max_T,samp500_mean_T,samp500_median_T,samp500_p90_T,samp500_max_T,default_T\n");
        for (auto& M : maps) { auto W = compute_win_b(M); int n = M.n;
            vector<long> hist(65536, 0); long cnt = 0, forced = 0;
            for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) if (M.d(p, a) >= 8) for (int b = 0; b < n; b++) if (M.d(p, b) >= 8) { int w = W.at(p, a, b); cnt++; if (w) { forced++; hist[w]++; } }
            auto q = [&](const vector<long>& h, long tot, double fr) { long need = (long)ceil(fr * tot); long acc = 0; for (int t = 0; t < 65536; t++) { acc += h[t]; if (acc >= need) return t; } return -1; };
            double mean = 0; int mx = 0; for (int t = 0; t < 65536; t++) if (hist[t]) { mean += (double)t * hist[t]; mx = t; } mean /= forced;
            vector<int> sv; for (int e = 0; e < 500; e++) { RNG rng(e); int p, g[4]; sample_start(M, 2, 0, rng, p, g); sv.push_back(W.at(p, g[0], g[1])); }
            sort(sv.begin(), sv.end()); double sm = accumulate(sv.begin(), sv.end(), 0.0) / 500;
            double smed = 0.5 * (sv[249] + sv[250]); int sp90 = sv[(int)ceil(0.9 * 500) - 1];
            size_t ent = (size_t)n * n * n;
            fprintf(f, "%s,%d,%zu,%zu,%d,%.1f,%ld,%.6f,%.3f,%d,%d,%d,%.3f,%.1f,%d,%d,%d\n", M.name.c_str(), n, ent, ent * 2, W.sweeps, W.secs, cnt, (double)forced / cnt, mean, q(hist, forced, 0.5), q(hist, forced, 0.9), mx,
                sm, smed, sp90, sv.back(), W.at(M.pstart, M.gstart[0], M.gstart[1]));
            fflush(f); fprintf(stderr, "rgame %s done\n", M.name.c_str()); }
        fclose(f); return 0;
    }
    if (mode == "ropt") {
        // R-opt(P) k=2, P in {3,5}: optimal ghosts knowing P; survival form, doubles, canonical a<=b in full n^3 index
        int mi = atoi(argv[2]); int P = atoi(argv[3]); const Map& M = maps[mi]; int n = M.n;
        Win W = compute_win_b(M);
        auto id = [n](int p, int a, int b) -> size_t { if (a > b) swap(a, b); return ((size_t)p * n + a) * n + b; };
        size_t N = (size_t)n * n * n; vector<uint8_t> mask(N, 0);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) for (int b = a; b < n; b++) { if (p == a || p == b) continue; int gg[2] = {a, b};
            mask[id(p, a, b)] = (P == 5) ? p5_mask(M, W, p, gg) : pac_mask(P, M, p, gg, 2); }
        vector<double> E(N, 1.0), NE(N, 1.0);
        FILE* f = fopen((OUT + "ropt_k2.csv").c_str(), "a");
        auto T0 = chrono::steady_clock::now();
        for (int h = 1; h <= 150; h++) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int p = 0; p < n; p++) { const auto& O = M.po[p]; int no = O.size();
                for (int a = 0; a < n; a++) for (int b = a; b < n; b++) { size_t s = ((size_t)p * n + a) * n + b; if (p == a || p == b) { NE[s] = 0; continue; }
                    unsigned m = mask[s]; double inv = 1.0 / __builtin_popcount(m); double best = 1e300;
                    for (int an : M.gl[a]) for (int bn : M.gl[b]) { double v = 0;
                        for (int i = 0; i < no; i++) if (m >> i & 1) { int o = O[i]; if (!(capt(p, o, a, an) || capt(p, o, b, bn))) v += E[id(o, an, bn)]; }
                        v *= inv; if (v < best) best = v; }
                    NE[s] = best; } }
            swap(E, NE);
            if (h == 50 || h == 100 || h == 150) {
                auto ps = prot_mean(M, [&](int p, int a, int b) { return 1.0 - E[id(p, a, b)]; });
                double mx = 0; long nz = 0, cnt = 0; for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) if (M.d(p, a) >= 8) for (int b = a; b < n; b++) if (M.d(p, b) >= 8) { double e = E[id(p, a, b)]; mx = max(mx, e); nz += (e > 0); cnt++; }
                auto se = prot_mean(M, [&](int p, int a, int b) { return E[id(p, a, b)]; });
                fprintf(f, "%s,P%d,%d,%.9f,%.9f,%.9f,%.3e,%.3e,%.3e,%.6f,%.9f,%.1f\n", M.name.c_str(), P, h, ps.exact_mean, ps.samp_mean, 1.0 - mx, mx, se.exact_mean, se.samp_mean, (double)nz / cnt, 1.0 - E[id(M.pstart, M.gstart[0], M.gstart[1])], chrono::duration<double>(chrono::steady_clock::now() - T0).count());
                fflush(f); }
        }
        fclose(f); hwm("ropt"); return 0;
    }
    if (mode == "eval") {
        // exact policy evaluation: Pac-Man P in {3,5} vs ghosts G in {2,5}, k=2, ordered states; V_t = P(capture within t)
        int mi = atoi(argv[2]), P = atoi(argv[3]), G = atoi(argv[4]); int HMX = argc > 5 ? atoi(argv[5]) : 150; const Map& M = maps[mi]; int n = M.n;
        Win W = compute_win_b(M);
        size_t N = (size_t)n * n * n; auto id = [n](int p, int a, int b) -> size_t { return ((size_t)p * n + a) * n + b; };
        vector<uint8_t> mask(N, 0);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) { if (p == a || p == b) continue; int gg[2] = {a, b};
            mask[id(p, a, b)] = (P == 5) ? p5_mask(M, W, p, gg) : pac_mask(P, M, p, gg, 2); }
        W.w.clear(); W.w.shrink_to_fit();
        vector<double> V(N, 0.0), NV(N, 0.0);
        auto T0 = chrono::steady_clock::now();
        string fn = OUT + "eval_curve_" + M.name + "_P" + to_string(P) + "_G" + to_string(G) + ".csv";
        FILE* fc = fopen(fn.c_str(), "w"); fprintf(fc, "t,prot_exact_meanV,samp500_meanV\n");
        FILE* f = fopen((OUT + "eval_k2.csv").c_str(), "a");
        double r100e = 0, r100s = 0, r150e = 0, r150s = 0; // RMST = sum_{t=0}^{cap-1} (1 - meanV_t)
        r100e += 1; r100s += 1; r150e += 1; r150s += 1; // t=0 term, V_0 = 0
        for (int h = 1; h <= HMX; h++) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int p = 0; p < n; p++) { const auto& O = M.po[p]; int no = O.size();
                for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) { size_t s = id(p, a, b); if (p == a || p == b) { NV[s] = 1; continue; }
                    int g[2] = {a, b}; JW D[16]; int nd = (G == 5) ? g5_dist_fast(M, p, g, D) : g2_dist(M, p, g, D);
                    unsigned m = mask[s]; double inv = 1.0 / __builtin_popcount(m); double v = 0;
                    for (int i = 0; i < no; i++) if (m >> i & 1) { int o = O[i]; double vo = 0;
                        for (int q = 0; q < nd; q++) { double x = (capt(p, o, a, D[q].a) || capt(p, o, b, D[q].b)) ? 1.0 : V[id(o, D[q].a, D[q].b)]; vo += D[q].w * x; }
                        v += vo; }
                    NV[s] = v * inv; } }
            swap(V, NV);
            auto ps = prot_mean(M, [&](int p, int a, int b) { return V[id(p, a, b)]; });
            fprintf(fc, "%d,%.9f,%.9f\n", h, ps.exact_mean, ps.samp_mean);
            if (h < 100) { r100e += 1 - ps.exact_mean; r100s += 1 - ps.samp_mean; }
            if (h < 150) { r150e += 1 - ps.exact_mean; r150s += 1 - ps.samp_mean; }
            if (h == 50 || h == 100 || h == 150) {
                fprintf(f, "%s,P%d,G%d,%d,%.9f,%.9f,%.9f,%.4f,%.4f,%.4f,%.4f,%.1f\n", M.name.c_str(), P, G, h, ps.exact_mean, ps.samp_mean, V[id(M.pstart, M.gstart[0], M.gstart[1])],
                    h >= 100 ? r100e : -1.0, h >= 100 ? r100s : -1.0, h >= 150 ? r150e : -1.0, h >= 150 ? r150s : -1.0, chrono::duration<double>(chrono::steady_clock::now() - T0).count());
                fflush(f); }
            if (h % 25 == 0) fprintf(stderr, "eval %s P%d G%d h=%d %.0fs\n", M.name.c_str(), P, G, h, chrono::duration<double>(chrono::steady_clock::now() - T0).count());
        }
        fclose(f); fclose(fc); hwm("eval"); return 0;
    }
    return 0;
}
