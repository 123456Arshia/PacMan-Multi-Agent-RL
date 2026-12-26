// wf2_heur: scripted Pac-Man policies P0-P4 vs ghost heuristics G0-G4 under the wf2 simulation contract,
// plus R-opt(P) for k=1 (exact finite-horizon MDP, ghosts know Pac-Man's policy).
// Build: g++ -std=c++20 -O2 -march=native -fopenmp sim.cpp -o sim
// Modes:  ./sim test            -- self-checks (P4 decomposition vs brute force, G3 SIMD vs scalar, map sizes)
//         ./sim run  out.csv g12.csv   -- full matrix
//         ./sim ropt1 out.csv   -- R-opt(P) for k=1, all maps, P0..P4
//         ./sim ropt2 out.csv mapidx P   -- R-opt(P) for k=2 on one map (unordered ghost pair)
#include <bits/stdc++.h>
#include <immintrin.h>
#include <omp.h>
using namespace std;

static const int R = 20, C = 29;
static const string MAPDIR = "/tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf2_maps/maps/";
using RNG = mt19937_64;

struct Map {
    string name, family, split;
    int n = 0, S = 0;                 // cells, padded stride (multiple of 32)
    vector<int> rr, cc;
    vector<vector<int>> gl;           // ghost legal moves (neighbour cells), order U,D,L,R
    vector<vector<int>> po;           // Pac-Man options: STAY first, then U,D,L,R legal
    vector<uint8_t> D;                // n x S all-pairs BFS distances, pad = 255
    int pstart = -1; vector<int> gstart;
    inline int d(int a, int b) const { return D[(size_t)a * S + b]; }
    inline const uint8_t* row(int a) const { return &D[(size_t)a * S]; }
    inline int man(int a, int b) const { return abs(rr[a] - rr[b]) + abs(cc[a] - cc[b]); }
};

Map load(const string& name, const string& fam, const string& split) {
    Map m; m.name = name; m.family = fam; m.split = split;
    string path = MAPDIR + name + ".txt";
    ifstream f(path); if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    vector<string> g; string s;
    while ((int)g.size() < R && getline(f, s)) g.push_back(s);
    if ((int)g.size() != R) { fprintf(stderr, "short map\n"); exit(1); }
    for (auto& x : g) if ((int)x.size() < C) { fprintf(stderr, "short row\n"); exit(1); }
    bool vend = (name == "vendored");
    auto wall = [&](int r, int c) { if (r < 0 || r >= R || c < 0 || c >= C) return true; char ch = g[r][c];
        if (ch == '1') return true; if (vend && (ch == '2' || ch == '3' || ch == 'g')) return true; return false; };
    int pr = -1, pc = -1; vector<pair<int,int>> G;
    for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) { if (g[r][c] == 'p') { pr = r; pc = c; } if (!vend && g[r][c] == 'G') G.push_back({r, c}); }
    if (vend) G = {{7,12},{7,13},{7,15},{7,16}};
    // component containing p
    vector<int> id(R * C, -1);
    if (pr < 0) { fprintf(stderr, "no p\n"); exit(1); }
    deque<pair<int,int>> q{{pr, pc}}; id[pr * C + pc] = 0; m.rr.push_back(pr); m.cc.push_back(pc);
    int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
    while (!q.empty()) { auto [r, c] = q.front(); q.pop_front();
        for (int k = 0; k < 4; k++) { int a = r + dr[k], b = c + dc[k]; if (wall(a, b) || id[a * C + b] >= 0) continue;
            id[a * C + b] = m.rr.size(); m.rr.push_back(a); m.cc.push_back(b); q.push_back({a, b}); } }
    m.n = m.rr.size(); m.S = (m.n + 31) / 32 * 32;
    m.gl.assign(m.n, {}); m.po.assign(m.n, {});
    for (int i = 0; i < m.n; i++) { m.po[i].push_back(i);
        for (int k = 0; k < 4; k++) { int a = m.rr[i] + dr[k], b = m.cc[i] + dc[k]; if (wall(a, b)) continue; int j = id[a * C + b]; m.gl[i].push_back(j); m.po[i].push_back(j); } }
    m.D.assign((size_t)m.n * m.S, 255);
    for (int s0 = 0; s0 < m.n; s0++) { uint8_t* D = &m.D[(size_t)s0 * m.S]; vector<int> qq{s0}; D[s0] = 0;
        for (size_t h = 0; h < qq.size(); h++) { int u = qq[h]; for (int v : m.gl[u]) if (D[v] == 255) { D[v] = D[u] + 1; qq.push_back(v); } } }
    m.pstart = id[pr * C + pc];
    for (auto [r, c] : G) { int j = id[r * C + c]; if (j < 0) { fprintf(stderr, "ghost start off component\n"); exit(1); } m.gstart.push_back(j); }
    return m;
}

static inline int rint(RNG& rng, int n) { return uniform_int_distribution<int>(0, n - 1)(rng); }
static inline bool capt(int p, int pn, int g, int gn) { return gn == pn || (gn == p && g == pn); }

// ------------------------------------------------------------ Pac-Man policies
// returns new Pac-Man cell
int pac_act(int P, const Map& M, int p, const int* g, int k, RNG& rng) {
    const auto& O = M.po[p];
    int no = O.size();
    if (P == 0) return p;
    if (P == 1) return O[rint(rng, no)];
    int best = INT_MIN, cnt = 0, choice = p;
    for (int i = 0; i < no; i++) {
        int o = O[i], sc;
        if (P == 2) { sc = INT_MAX; for (int j = 0; j < k; j++) sc = min(sc, M.man(o, g[j])); }
        else if (P == 3) { sc = INT_MAX; for (int j = 0; j < k; j++) sc = min(sc, M.d(o, g[j])); }
        else { // P4: worst case over joint ghost replies; min over the product of per-ghost minima == per-ghost decomposition
            sc = INT_MAX;
            for (int j = 0; j < k && sc != INT_MIN; j++) for (int gm : M.gl[g[j]]) {
                if (capt(p, o, g[j], gm)) { sc = INT_MIN; break; }
                sc = min(sc, M.d(o, gm)); }
        }
        if (sc > best) { best = sc; cnt = 1; choice = o; }
        else if (sc == best) { cnt++; if (rint(rng, cnt) == 0) choice = o; }
    }
    return choice;
}

// brute-force P4 value per option (for test)
vector<int> p4_brute(const Map& M, int p, const int* g, int k) {
    vector<int> vals;
    for (int o : M.po[p]) {
        int worst = INT_MAX;
        vector<int> idx(k, 0);
        while (true) {
            int sc = INT_MAX; bool cap = false;
            for (int j = 0; j < k; j++) { int gm = M.gl[g[j]][idx[j]]; if (capt(p, o, g[j], gm)) cap = true; sc = min(sc, M.d(o, gm)); }
            if (cap) sc = INT_MIN; worst = min(worst, sc);
            int j = 0; while (j < k) { if (++idx[j] < (int)M.gl[g[j]].size()) break; idx[j] = 0; j++; } if (j == k) break;
        }
        vals.push_back(worst);
    }
    return vals;
}
vector<int> p4_fast(const Map& M, int p, const int* g, int k) {
    vector<int> vals;
    for (int o : M.po[p]) { int sc = INT_MAX;
        for (int j = 0; j < k && sc != INT_MIN; j++) for (int gm : M.gl[g[j]]) { if (capt(p, o, g[j], gm)) { sc = INT_MIN; break; } sc = min(sc, M.d(o, gm)); }
        vals.push_back(sc); }
    return vals;
}

// ------------------------------------------------------------ ghost heuristics
// count of cells c with dpac[c] < m[c]  (unsigned bytes; pad bytes are 255 in both -> not counted)
static inline int count_lt(const uint8_t* dp, const uint8_t* m, int S) {
    int cnt = 0;
    for (int i = 0; i < S; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i*)(dp + i)), b = _mm256_loadu_si256((const __m256i*)(m + i));
        __m256i mx = _mm256_max_epu8(a, b); __m256i eq = _mm256_cmpeq_epi8(mx, a); // a>=b
        cnt += 32 - __builtin_popcount((unsigned)_mm256_movemask_epi8(eq));
    }
    return cnt;
}
static inline void vmin(uint8_t* out, const uint8_t* a, const uint8_t* b, int S) {
    for (int i = 0; i < S; i += 32) _mm256_storeu_si256((__m256i*)(out + i), _mm256_min_epu8(_mm256_loadu_si256((const __m256i*)(a + i)), _mm256_loadu_si256((const __m256i*)(b + i))));
}

struct G3Ctx { const Map* M; int p, k; const int* g; RNG* rng; uint8_t buf[4][512] __attribute__((aligned(32))); int cur[4];
    int bestS, bestSum, cnt; int best[4]; };
void g3_rec(G3Ctx& X, int j, const uint8_t* prev, int sumd) {
    const Map& M = *X.M;
    for (int gm : M.gl[X.g[j]]) {
        X.cur[j] = gm;
        const uint8_t* m;
        if (j == 0) m = M.row(gm); else { vmin(X.buf[j], prev, M.row(gm), M.S); m = X.buf[j]; }
        int sd = sumd + M.d(gm, X.p);
        if (j + 1 < X.k) { g3_rec(X, j + 1, m, sd); continue; }
        int s = count_lt(M.row(X.p), m, M.S);
        if (s < X.bestS || (s == X.bestS && sd < X.bestSum)) { X.bestS = s; X.bestSum = sd; X.cnt = 1; memcpy(X.best, X.cur, sizeof(int) * X.k); }
        else if (s == X.bestS && sd == X.bestSum) { X.cnt++; if (rint(*X.rng, X.cnt) == 0) memcpy(X.best, X.cur, sizeof(int) * X.k); }
    }
}
// scalar reference for test
pair<int,int> g3_score_scalar(const Map& M, int p, const int* gn, int k) {
    int s = 0, sd = 0; for (int j = 0; j < k; j++) sd += M.d(gn[j], p);
    for (int c = 0; c < M.n; c++) { int mm = 1000; for (int j = 0; j < k; j++) mm = min(mm, M.d(gn[j], c)); if (M.d(p, c) < mm) s++; }
    return {s, sd};
}

// G4 target for ghost j (0-indexed). Documented in REPORT.md.
int g4_target(const Map& M, int p, const int* g, int k, int j, RNG& rng) {
    if (k == 1 || j == 0) return p;
    int o = -1, od = INT_MAX;
    for (int i = 0; i < k; i++) if (i != j) { int dd = M.d(g[j], g[i]); if (dd < od) { od = dd; o = i; } }
    int dpg = M.d(p, g[j]);
    int m = min(j, dpg);
    const uint8_t* dp = M.row(p); const uint8_t* dO = M.row(g[o]); const uint8_t* dG = M.row(g[j]);
    int bestA = -1, bestB = INT_MAX, cnt = 0, t = p;
    for (int c = 0; c < M.n; c++) if (dp[c] == m) {
        int a = dO[c], b = dG[c];
        if (a > bestA || (a == bestA && b < bestB)) { bestA = a; bestB = b; cnt = 1; t = c; }
        else if (a == bestA && b == bestB) { cnt++; if (rint(rng, cnt) == 0) t = c; }
    }
    if (t == g[j]) t = p;
    return t;
}

// greedy step toward target t; metric: 0 = BFS, 1 = Manhattan
static inline int greedy_step(const Map& M, int g, int t, int metric, RNG& rng) {
    int best = INT_MAX, cnt = 0, ch = g;
    for (int gm : M.gl[g]) { int sc = metric ? M.man(gm, t) : M.d(gm, t);
        if (sc < best) { best = sc; cnt = 1; ch = gm; } else if (sc == best) { cnt++; if (rint(rng, cnt) == 0) ch = gm; } }
    return ch;
}

void ghost_act(int G, const Map& M, int p, const int* g, int k, RNG& rng, int* gn) {
    if (G == 0) { for (int j = 0; j < k; j++) { const auto& L = M.gl[g[j]]; gn[j] = L[rint(rng, L.size())]; } return; }
    if (G == 1) { for (int j = 0; j < k; j++) gn[j] = greedy_step(M, g[j], p, 1, rng); return; }
    if (G == 2) { for (int j = 0; j < k; j++) gn[j] = greedy_step(M, g[j], p, 0, rng); return; }
    if (G == 3) { G3Ctx X; X.M = &M; X.p = p; X.k = k; X.g = g; X.rng = &rng; X.bestS = INT_MAX; X.bestSum = INT_MAX; X.cnt = 0;
        g3_rec(X, 0, nullptr, 0); for (int j = 0; j < k; j++) gn[j] = X.best[j]; return; }
    // G4: targets computed from the same observed state s_t for all ghosts
    int tg[4]; for (int j = 0; j < k; j++) tg[j] = g4_target(M, p, g, k, j, rng);
    for (int j = 0; j < k; j++) gn[j] = greedy_step(M, g[j], tg[j], 0, rng);
}

// argmin sets for G1 / G2 (as bitmask over gl index)
static inline unsigned argset(const Map& M, int g, int p, int metric) {
    int best = INT_MAX; unsigned mask = 0; const auto& L = M.gl[g];
    for (int i = 0; i < (int)L.size(); i++) { int sc = metric ? M.man(L[i], p) : M.d(L[i], p);
        if (sc < best) { best = sc; mask = 1u << i; } else if (sc == best) mask |= 1u << i; }
    return mask;
}

// ------------------------------------------------------------ simulation
static const int H = 500;
struct Cfg { int mi, start, k, P, G; };
struct Res { long eps = 0, caps = 0, cap200 = 0, timeouts = 0, steps = 0, share = 0; double sumT = 0, pac_ns = 0, gh_ns = 0;
    vector<int> times; double med = -1, mean_cap = -1;
    // G1/G2 diff stats (k=2, G in {1,2}): per step
    long g12_steps = 0, g12_disjoint = 0, g12_notident = 0; double g12_expdiff = 0; };

void sample_start(const Map& M, int k, int start, RNG& rng, int& p, int* g) {
    if (start == 1) { p = M.pstart; for (int j = 0; j < k; j++) g[j] = M.gstart[j]; return; }
    while (true) { p = rint(rng, M.n); bool ok = true; for (int j = 0; j < k; j++) { g[j] = rint(rng, M.n); if (M.d(p, g[j]) < 8) ok = false; } if (ok) return; }
}

Res run_cfg(const vector<Map>& maps, const Cfg& c, int neps) {
    const Map& M = maps[c.mi]; Res r;
    for (int e = 0; e < neps; e++) {
        RNG rng(e);
        int p, g[4], gn[4]; sample_start(M, c.k, c.start, rng, p, g);
        int T = 0;
        for (int t = 1; t <= H; t++) {
            if (c.k == 2 && (c.G == 1 || c.G == 2)) {
                bool disj = false, nid = false; double same = 1.0;
                for (int j = 0; j < 2; j++) { unsigned a = argset(M, g[j], p, 1), b = argset(M, g[j], p, 0);
                    if (!(a & b)) disj = true; if (a != b) nid = true;
                    same *= (double)__builtin_popcount(a & b) / (__builtin_popcount(a) * __builtin_popcount(b)); }
                r.g12_steps++; r.g12_disjoint += disj; r.g12_notident += nid; r.g12_expdiff += 1.0 - same;
            }
            auto t0 = chrono::steady_clock::now();
            int pn = pac_act(c.P, M, p, g, c.k, rng);
            auto t1 = chrono::steady_clock::now();
            ghost_act(c.G, M, p, g, c.k, rng, gn);
            auto t2 = chrono::steady_clock::now();
            r.pac_ns += chrono::duration<double, nano>(t1 - t0).count(); r.gh_ns += chrono::duration<double, nano>(t2 - t1).count();
            r.steps++;
            bool cap = false; for (int j = 0; j < c.k; j++) if (capt(p, pn, g[j], gn[j])) cap = true;
            bool sh = false; for (int a = 0; a < c.k; a++) for (int b = a + 1; b < c.k; b++) if (gn[a] == gn[b]) sh = true;
            r.share += sh;
            p = pn; for (int j = 0; j < c.k; j++) g[j] = gn[j];
            if (cap) { T = t; break; }
        }
        r.eps++;
        if (T) { r.caps++; if (T <= 200) r.cap200++; r.times.push_back(T); r.sumT += T; } else { r.timeouts++; r.sumT += H; }
    }
    if (!r.times.empty()) { auto v = r.times; sort(v.begin(), v.end()); size_t m = v.size(); r.med = (m % 2) ? v[m / 2] : 0.5 * (v[m / 2 - 1] + v[m / 2]);
        r.mean_cap = accumulate(v.begin(), v.end(), 0.0) / m; }
    return r;
}

pair<double,double> wilson(long x, long n) { if (!n) return {0, 0}; double z = 1.959963984540054, ph = (double)x / n;
    double den = 1 + z * z / n, cen = (ph + z * z / (2.0 * n)) / den, hw = z * sqrt(ph * (1 - ph) / n + z * z / (4.0 * n * n)) / den; return {max(0.0, cen - hw), min(1.0, cen + hw)}; }

vector<Map> load_all() {
    return { load("arena_pillars", "F-debug", "debug"), load("vendored", "F-vendored", "train"), load("branch_a", "F-branch", "train"),
             load("loops_a", "F-loops", "train"), load("loops_b", "F-loops", "validation"), load("choke_rooms", "F-chokepoints", "test-heldout-family") };
}

// ------------------------------------------------------------ R-opt k=1
// policy distribution of Pac-Man as bitmask over po index (uniform over set bits)
unsigned pac_mask(int P, const Map& M, int p, const int* g, int k) {
    const auto& O = M.po[p]; int no = O.size();
    if (P == 0) return 1u; if (P == 1) return (1u << no) - 1;
    int best = INT_MIN; unsigned mask = 0;
    for (int i = 0; i < no; i++) { int o = O[i], sc = INT_MAX;
        if (P == 2) { for (int j = 0; j < k; j++) sc = min(sc, M.man(o, g[j])); }
        else if (P == 3) { for (int j = 0; j < k; j++) sc = min(sc, M.d(o, g[j])); }
        else { for (int j = 0; j < k && sc != INT_MIN; j++) for (int gm : M.gl[g[j]]) { if (capt(p, o, g[j], gm)) { sc = INT_MIN; break; } sc = min(sc, M.d(o, gm)); } }
        if (sc > best) { best = sc; mask = 1u << i; } else if (sc == best) mask |= 1u << i; }
    return mask;
}

int main(int argc, char** argv) {
    string mode = argc > 1 ? argv[1] : "test";
    auto maps = load_all();
    if (mode == "test") {
        for (auto& M : maps) { int mx = 0; for (size_t i = 0; i < M.D.size(); i++) if (M.D[i] != 255) mx = max(mx, (int)M.D[i]);
            printf("%s n=%d S=%d diam=%d p=(%d,%d) G=", M.name.c_str(), M.n, M.S, mx, M.rr[M.pstart], M.cc[M.pstart]);
            for (int x : M.gstart) printf("(%d,%d)", M.rr[x], M.cc[x]); printf("\n"); }
        RNG rng(123); long bad4 = 0, bad3 = 0, tests = 0;
        for (auto& M : maps) for (int it = 0; it < 4000; it++) { int k = 1 + it % 4, p = rint(rng, M.n), g[4]; for (int j = 0; j < k; j++) g[j] = rint(rng, M.n);
            if (it % 3 == 0) for (int j = 0; j < k; j++) { const auto& L = M.gl[p]; g[j] = L[rint(rng, L.size())]; } // adjacent ghosts
            tests++; if (p4_brute(M, p, g, k) != p4_fast(M, p, g, k)) bad4++;
            int gn[4]; for (int j = 0; j < k; j++) { const auto& L = M.gl[g[j]]; gn[j] = L[rint(rng, L.size())]; }
            // G3 vector count vs scalar
            uint8_t mm[512] __attribute__((aligned(32))); memcpy(mm, M.row(gn[0]), M.S); for (int j = 1; j < k; j++) vmin(mm, mm, M.row(gn[j]), M.S);
            if (count_lt(M.row(p), mm, M.S) != g3_score_scalar(M, p, gn, k).first) bad3++;
            // G3 chosen move is among scalar optimum
            int ch[4]; ghost_act(3, M, p, g, k, rng, ch); auto sc = g3_score_scalar(M, p, ch, k);
            int bs = INT_MAX, bsum = INT_MAX; vector<int> idx(k, 0);
            while (true) { int t[4]; for (int j = 0; j < k; j++) t[j] = M.gl[g[j]][idx[j]]; auto s = g3_score_scalar(M, p, t, k); if (s.first < bs || (s.first == bs && s.second < bsum)) { bs = s.first; bsum = s.second; }
                int j = 0; while (j < k) { if (++idx[j] < (int)M.gl[g[j]].size()) break; idx[j] = 0; j++; } if (j == k) break; }
            if (sc.first != bs || sc.second != bsum) bad3++;
        }
        printf("tests=%ld P4 mismatches=%ld G3 mismatches=%ld\n", tests, bad4, bad3);
        // timer overhead
        double tot = 0; for (int i = 0; i < 1000000; i++) { auto a = chrono::steady_clock::now(); auto b = chrono::steady_clock::now(); tot += chrono::duration<double, nano>(b - a).count(); }
        printf("timer pair overhead ns=%.1f\n", tot / 1e6);
        return 0;
    }
    if (mode == "run") {
        int neps = argc > 4 ? atoi(argv[4]) : 500;
        vector<Cfg> cfgs;
        for (int mi = 0; mi < (int)maps.size(); mi++) for (int st = 0; st < 2; st++) for (int k = 1; k <= 4; k++) for (int P = 0; P <= 4; P++) for (int G = 0; G <= 4; G++) cfgs.push_back({mi, st, k, P, G});
        // expensive first
        stable_sort(cfgs.begin(), cfgs.end(), [](const Cfg& a, const Cfg& b) { auto w = [](const Cfg& c) { return (c.G == 3 ? (1 << (2 * c.k)) : 1) * 1.0; }; return w(a) > w(b); });
        vector<Res> res(cfgs.size());
        auto T0 = chrono::steady_clock::now(); atomic<int> done{0};
        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < (int)cfgs.size(); i++) { res[i] = run_cfg(maps, cfgs[i], neps); int d = ++done; if (d % 100 == 0) { fprintf(stderr, "%d/%zu %.0fs\n", d, cfgs.size(), chrono::duration<double>(chrono::steady_clock::now() - T0).count()); } }
        FILE* f = fopen(argv[2], "w"); FILE* f2 = fopen(argv[3], "w");
        fprintf(f, "map,family,split,start,k,P,G,eps,captures,rate,wilson_lo,wilson_hi,cap200,rate200,median_T,mean_T_cap,rmst500,timeouts,steps,share_frac,pac_us,ghost_us\n");
        fprintf(f2, "map,start,k,P,G,steps,frac_disjoint,frac_not_identical,expected_frac_differ\n");
        for (size_t i = 0; i < cfgs.size(); i++) { auto& c = cfgs[i]; auto& r = res[i]; const Map& M = maps[c.mi]; auto w = wilson(r.caps, r.eps);
            fprintf(f, "%s,%s,%s,%s,%d,P%d,G%d,%ld,%ld,%.4f,%.4f,%.4f,%ld,%.4f,%.1f,%.2f,%.2f,%ld,%ld,%.4f,%.4f,%.4f\n", M.name.c_str(), M.family.c_str(), M.split.c_str(), c.start ? "default" : "random",
                c.k, c.P, c.G, r.eps, r.caps, (double)r.caps / r.eps, w.first, w.second, r.cap200, (double)r.cap200 / r.eps, r.med, r.mean_cap, r.sumT / r.eps, r.timeouts, r.steps,
                (double)r.share / max(1L, r.steps), r.pac_ns / 1000.0 / max(1L, r.steps), r.gh_ns / 1000.0 / max(1L, r.steps));
            if (r.g12_steps) fprintf(f2, "%s,%s,%d,P%d,G%d,%ld,%.4f,%.4f,%.4f\n", M.name.c_str(), c.start ? "default" : "random", c.k, c.P, c.G, r.g12_steps,
                (double)r.g12_disjoint / r.g12_steps, (double)r.g12_notident / r.g12_steps, r.g12_expdiff / r.g12_steps);
        }
        fclose(f); fclose(f2);
        fprintf(stderr, "total %.1fs\n", chrono::duration<double>(chrono::steady_clock::now() - T0).count());
        return 0;
    }
    if (mode == "ropt1") {
        FILE* f = fopen(argv[2], "w");
        fprintf(f, "map,P,mean_V500_random500,mean_V200_random500,V500_default,V200_default,mean_V500_allstarts,mean_V200_allstarts,frac_allstarts_V500_ge_0.999,min_V500_allstarts,n_allstarts\n");
        for (auto& M : maps) for (int P = 0; P <= 4; P++) {
            int n = M.n; size_t N = (size_t)n * n; // state (p,g) index p*n+g
            vector<uint8_t> mask(N);
            for (int p = 0; p < n; p++) for (int g = 0; g < n; g++) { int gg[1] = {g}; mask[(size_t)p * n + g] = pac_mask(P, M, p, gg, 1); }
            vector<float> V(N, 0.f), NV(N), V200;
            for (int h = 1; h <= H; h++) {
                #pragma omp parallel for schedule(static)
                for (int p = 0; p < n; p++) { const auto& O = M.po[p];
                    for (int g = 0; g < n; g++) { size_t s = (size_t)p * n + g; if (p == g) { NV[s] = 1.f; continue; }
                        unsigned m = mask[s]; float inv = 1.f / __builtin_popcount(m); float best = 0.f;
                        for (int gm : M.gl[g]) { float v = 0.f;
                            for (int i = 0; i < (int)O.size(); i++) if (m >> i & 1) { int o = O[i]; v += capt(p, o, g, gm) ? 1.f : V[(size_t)o * n + gm]; }
                            best = max(best, v * inv); }
                        NV[s] = best; } }
                swap(V, NV); if (h == 200) V200 = V;
            }
            double a5 = 0, a2 = 0; for (int e = 0; e < 500; e++) { RNG rng(e); int p, g[4]; sample_start(M, 1, 0, rng, p, g); a5 += V[(size_t)p * n + g[0]]; a2 += V200[(size_t)p * n + g[0]]; }
            double s5 = 0, s2 = 0, mn = 1; long cnt = 0, hi = 0;
            for (int p = 0; p < n; p++) for (int g = 0; g < n; g++) if (M.d(p, g) >= 8) { cnt++; double v = V[(size_t)p * n + g]; s5 += v; s2 += V200[(size_t)p * n + g]; mn = min(mn, v); if (v >= 0.999) hi++; }
            size_t ds = (size_t)M.pstart * n + M.gstart[0];
            fprintf(f, "%s,P%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%ld\n", M.name.c_str(), P, a5 / 500, a2 / 500, V[ds], V200[ds], s5 / cnt, s2 / cnt, (double)hi / cnt, mn, cnt);
            fflush(f); fprintf(stderr, "ropt1 %s P%d done\n", M.name.c_str(), P);
        }
        fclose(f); return 0;
    }
    if (mode == "ropt2") {
        // k=2, state (p, a<=b). Ghosts know Pac-Man's policy P. Joint ghost action = 16 combos.
        int mi = atoi(argv[3]), P = atoi(argv[4]); const Map& M = maps[mi]; int n = M.n;
        auto id = [n](int p, int a, int b) -> size_t { if (a > b) swap(a, b); return ((size_t)p * n + a) * n + b; };
        size_t N = (size_t)n * n * n;
        vector<uint8_t> mask(N, 0);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int p = 0; p < n; p++) for (int a = 0; a < n; a++) for (int b = a; b < n; b++) { int gg[2] = {a, b}; mask[id(p, a, b)] = pac_mask(P, M, p, gg, 2); }
        vector<float> V(N, 0.f), NV(N, 0.f), V200;
        auto T0 = chrono::steady_clock::now();
        for (int h = 1; h <= H; h++) {
            #pragma omp parallel for schedule(dynamic, 1)
            for (int p = 0; p < n; p++) { const auto& O = M.po[p]; int no = O.size();
                for (int a = 0; a < n; a++) for (int b = a; b < n; b++) { size_t s = id(p, a, b); if (p == a || p == b) { NV[s] = 1.f; continue; }
                    unsigned m = mask[s]; float inv = 1.f / __builtin_popcount(m); float best = 0.f;
                    for (int an : M.gl[a]) for (int bn : M.gl[b]) { float v = 0.f;
                        for (int i = 0; i < no; i++) if (m >> i & 1) { int o = O[i]; v += (capt(p, o, a, an) || capt(p, o, b, bn)) ? 1.f : V[id(o, an, bn)]; }
                        best = max(best, v * inv); if (best >= 1.f) break; }
                    NV[s] = best; } }
            swap(V, NV); if (h == 200) V200 = V;
            if (h % 50 == 0) fprintf(stderr, "ropt2 %s P%d h=%d %.0fs\n", M.name.c_str(), P, h, chrono::duration<double>(chrono::steady_clock::now() - T0).count());
        }
        double a5 = 0, a2 = 0; for (int e = 0; e < 500; e++) { RNG rng(e); int p, g[4]; sample_start(M, 2, 0, rng, p, g); a5 += V[id(p, g[0], g[1])]; a2 += V200[id(p, g[0], g[1])]; }
        size_t ds = id(M.pstart, M.gstart[0], M.gstart[1]);
        FILE* f = fopen(argv[2], "a");
        fprintf(f, "%s,P%d,%.4f,%.4f,%.4f,%.4f\n", M.name.c_str(), P, a5 / 500, a2 / 500, V[ds], V200[ds]);
        fclose(f); return 0;
    }
    return 0;
}
