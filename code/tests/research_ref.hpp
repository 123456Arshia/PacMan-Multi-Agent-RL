// Test-only copy of the research reference code
// (experiments/2026-11-08_feasibility/heuristics/sim.cpp and stage0/stage0.cpp), kept as close to
// verbatim as possible so the production port can be compared with it. Changes: namespace ref,
// map directory passed in, AVX intrinsics replaced by their scalar equivalents (the research test
// checks they agree), and the *_set functions, which enumerate the argmin sets that the research
// sampling code draws from uniformly.
#pragma once
// clang-format off
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#pragma GCC diagnostic ignored "-Warray-bounds"
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#pragma GCC diagnostic ignored "-Wsign-compare"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ref {
using namespace std;

static const int R = 20, C = 29;
using RNG = mt19937_64;

struct Map {
    string name;
    int n = 0, S = 0;
    vector<int> rr, cc;
    vector<vector<int>> gl; // ghost legal moves (neighbour cells), order U,D,L,R
    vector<vector<int>> po; // Pac-Man options: STAY first, then U,D,L,R legal
    vector<uint8_t> D;      // n x S all-pairs BFS distances, pad = 255
    int pstart = -1;
    vector<int> gstart;
    inline int d(int a, int b) const { return D[(size_t)a * S + b]; }
    inline const uint8_t* row(int a) const { return &D[(size_t)a * S]; }
    inline int man(int a, int b) const { return abs(rr[a] - rr[b]) + abs(cc[a] - cc[b]); }
};

inline Map load(const string& dir, const string& name) {
    Map m;
    m.name = name;
    string path = dir + name + ".txt";
    ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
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

// ------------------------------------------------------------ Pac-Man policies (P1-P3)
inline int pac_act(int P, const Map& M, int p, const int* g, int k, RNG& rng) {
    const auto& O = M.po[p];
    int no = O.size();
    if (P == 0) return p;
    if (P == 1) return O[rint(rng, no)];
    int best = INT_MIN, cnt = 0, choice = p;
    for (int i = 0; i < no; i++) {
        int o = O[i], sc = INT_MAX;
        if (P == 2) { for (int j = 0; j < k; j++) sc = min(sc, M.man(o, g[j])); }
        else { for (int j = 0; j < k; j++) sc = min(sc, M.d(o, g[j])); }
        if (sc > best) { best = sc; cnt = 1; choice = o; }
        else if (sc == best) { cnt++; if (rint(rng, cnt) == 0) choice = o; }
    }
    return choice;
}
inline unsigned pac_mask(int P, const Map& M, int p, const int* g, int k) {
    const auto& O = M.po[p]; int no = O.size();
    if (P == 0) return 1u; if (P == 1) return (1u << no) - 1;
    int best = INT_MIN; unsigned mask = 0;
    for (int i = 0; i < no; i++) { int o = O[i], sc = INT_MAX;
        if (P == 2) { for (int j = 0; j < k; j++) sc = min(sc, M.man(o, g[j])); }
        else { for (int j = 0; j < k; j++) sc = min(sc, M.d(o, g[j])); }
        if (sc > best) { best = sc; mask = 1u << i; } else if (sc == best) mask |= 1u << i; }
    return mask;
}

// ------------------------------------------------------------ ghost heuristics
static inline int count_lt(const uint8_t* dp, const uint8_t* m, int S) {
    int cnt = 0; for (int i = 0; i < S; i++) cnt += dp[i] < m[i]; return cnt;
}
static inline void vmin(uint8_t* out, const uint8_t* a, const uint8_t* b, int S) {
    for (int i = 0; i < S; i++) out[i] = min(a[i], b[i]);
}

struct G3Ctx { const Map* M; int p, k; const int* g; RNG* rng; uint8_t buf[4][512]; int cur[4];
    int bestS, bestSum, cnt; int best[4]; };
inline void g3_rec(G3Ctx& X, int j, const uint8_t* prev, int sumd) {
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
inline pair<int,int> g3_score_scalar(const Map& M, int p, const int* gn, int k) {
    int s = 0, sd = 0; for (int j = 0; j < k; j++) sd += M.d(gn[j], p);
    for (int c = 0; c < M.n; c++) { int mm = 1000; for (int j = 0; j < k; j++) mm = min(mm, M.d(gn[j], c)); if (M.d(p, c) < mm) s++; }
    return {s, sd};
}
inline int g4_target(const Map& M, int p, const int* g, int k, int j, RNG& rng) {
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
static inline int greedy_step(const Map& M, int g, int t, int metric, RNG& rng) {
    int best = INT_MAX, cnt = 0, ch = g;
    for (int gm : M.gl[g]) { int sc = metric ? M.man(gm, t) : M.d(gm, t);
        if (sc < best) { best = sc; cnt = 1; ch = gm; } else if (sc == best) { cnt++; if (rint(rng, cnt) == 0) ch = gm; } }
    return ch;
}
inline void ghost_act(int G, const Map& M, int p, const int* g, int k, RNG& rng, int* gn) {
    if (G == 0) { for (int j = 0; j < k; j++) { const auto& L = M.gl[g[j]]; gn[j] = L[rint(rng, L.size())]; } return; }
    if (G == 1) { for (int j = 0; j < k; j++) gn[j] = greedy_step(M, g[j], p, 1, rng); return; }
    if (G == 2) { for (int j = 0; j < k; j++) gn[j] = greedy_step(M, g[j], p, 0, rng); return; }
    if (G == 3) { G3Ctx X; X.M = &M; X.p = p; X.k = k; X.g = g; X.rng = &rng; X.bestS = INT_MAX; X.bestSum = INT_MAX; X.cnt = 0;
        g3_rec(X, 0, nullptr, 0); for (int j = 0; j < k; j++) gn[j] = X.best[j]; return; }
    int tg[4]; for (int j = 0; j < k; j++) tg[j] = g4_target(M, p, g, k, j, rng);
    for (int j = 0; j < k; j++) gn[j] = greedy_step(M, g[j], tg[j], 0, rng);
}
static inline unsigned argset(const Map& M, int g, int p, int metric) {
    int best = INT_MAX; unsigned mask = 0; const auto& L = M.gl[g];
    for (int i = 0; i < (int)L.size(); i++) { int sc = metric ? M.man(L[i], p) : M.d(L[i], p);
        if (sc < best) { best = sc; mask = 1u << i; } else if (sc == best) mask |= 1u << i; }
    return mask;
}
inline void sample_start(const Map& M, int k, int start, RNG& rng, int& p, int* g) {
    if (start == 1) { p = M.pstart; for (int j = 0; j < k; j++) g[j] = M.gstart[j]; return; }
    while (true) { p = rint(rng, M.n); bool ok = true; for (int j = 0; j < k; j++) { g[j] = rint(rng, M.n); if (M.d(p, g[j]) < 8) ok = false; } if (ok) return; }
}

// ------------------------------------------------------------ G5 (stage0.cpp)
static inline int vor(const Map& M, int p, const int* x, int k) {
    uint8_t mm[512]; memcpy(mm, M.row(x[0]), M.S); for (int j = 1; j < k; j++) vmin(mm, mm, M.row(x[j]), M.S);
    return count_lt(M.row(p), mm, M.S);
}
struct OthCtx { const Map* M; int p, k; const int* g; int* x; vector<int> idx; RNG* rng; int bestS, bestSum, cnt; int best[4]; };
inline void oth_rec(OthCtx& X, int q, int sumd) {
    const Map& M = *X.M;
    if (q == (int)X.idx.size()) {
        int s = vor(M, X.p, X.x, X.k);
        if (s < X.bestS || (s == X.bestS && sumd < X.bestSum)) { X.bestS = s; X.bestSum = sumd; X.cnt = 1; memcpy(X.best, X.x, sizeof(int) * X.k); }
        else if (s == X.bestS && sumd == X.bestSum) { X.cnt++; if (rint(*X.rng, X.cnt) == 0) memcpy(X.best, X.x, sizeof(int) * X.k); }
        return; }
    int j = X.idx[q];
    for (int gm : M.gl[X.g[j]]) { X.x[j] = gm; oth_rec(X, q + 1, sumd + M.d(gm, X.p)); }
}
inline int g5_act(const Map& M, int p, const int* g, int k, RNG& rng, int* gn) {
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
struct JW { int a, b; double w; };
inline vector<JW> g5_dist_scalar(const Map& M, int p, const int* g) {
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
inline int g2_dist(const Map& M, int p, const int* g, JW* out) {
    int A[2][4], na[2];
    for (int j = 0; j < 2; j++) { int bd = INT_MAX; na[j] = 0; for (int x : M.gl[g[j]]) bd = min(bd, M.d(x, p)); for (int x : M.gl[g[j]]) if (M.d(x, p) == bd) A[j][na[j]++] = x; }
    int m = 0; for (int i = 0; i < na[0]; i++) for (int j = 0; j < na[1]; j++) out[m++] = {A[0][i], A[1][j], 1.0 / (na[0] * na[1])};
    return m;
}

// ------------------------------------------------------------ argmin sets (test additions)
// Each returns the set of joint next-cell tuples that the research sampling code can output.
using Tuple = vector<int>;
inline void product_sets(const vector<vector<int>>& per, set<Tuple>& out) {
    Tuple t(per.size());
    function<void(size_t)> rec = [&](size_t j) {
        if (j == per.size()) { out.insert(t); return; }
        for (int c : per[j]) { t[j] = c; rec(j + 1); } };
    rec(0);
}
inline vector<int> argset_cells(const Map& M, int g, int t, int metric) {
    unsigned mask = argset(M, g, t, metric); vector<int> v;
    for (int i = 0; i < (int)M.gl[g].size(); i++) if (mask >> i & 1) v.push_back(M.gl[g][i]);
    return v;
}
// all joint moves of the ghosts listed in idx (others fixed in x) minimising (vor, sum over idx of d)
inline set<Tuple> oth_set(const Map& M, int p, const int* g, int k, int* x, const vector<int>& idx) {
    set<Tuple> best; int bs = INT_MAX, bsum = INT_MAX;
    function<void(size_t, int)> rec = [&](size_t q, int sumd) {
        if (q == idx.size()) { int s = g3_score_scalar(M, p, x, k).first;
            if (s < bs || (s == bs && sumd < bsum)) { bs = s; bsum = sumd; best.clear(); }
            if (s == bs && sumd == bsum) best.insert(Tuple(x, x + k));
            return; }
        int j = idx[q]; for (int gm : M.gl[g[j]]) { x[j] = gm; rec(q + 1, sumd + M.d(gm, p)); } };
    rec(0, 0);
    return best;
}
inline set<Tuple> ghost_set(int G, const Map& M, int p, const int* g, int k) {
    set<Tuple> out;
    if (G == 0) { vector<vector<int>> per; for (int j = 0; j < k; j++) per.push_back(M.gl[g[j]]); product_sets(per, out); return out; }
    if (G == 1 || G == 2) { vector<vector<int>> per; for (int j = 0; j < k; j++) per.push_back(argset_cells(M, g[j], p, G == 1)); product_sets(per, out); return out; }
    if (G == 3) { int x[4]; vector<int> idx; for (int j = 0; j < k; j++) idx.push_back(j); return oth_set(M, p, g, k, x, idx); }
    if (G == 4) {
        vector<vector<int>> per;
        for (int j = 0; j < k; j++) {
            set<int> targets;
            if (k == 1 || j == 0) targets.insert(p);
            else {
                int o = -1, od = INT_MAX;
                for (int i = 0; i < k; i++) if (i != j) { int dd = M.d(g[j], g[i]); if (dd < od) { od = dd; o = i; } }
                int m = min(j, M.d(p, g[j])); int bestA = -1, bestB = INT_MAX; vector<int> T;
                for (int c = 0; c < M.n; c++) if (M.d(p, c) == m) { int a = M.d(g[o], c), b = M.d(g[j], c);
                    if (a > bestA || (a == bestA && b < bestB)) { bestA = a; bestB = b; T.clear(); }
                    if (a == bestA && b == bestB) T.push_back(c); }
                if (T.empty()) T.push_back(p);
                for (int t : T) targets.insert(t == g[j] ? p : t);
            }
            set<int> moves; for (int t : targets) for (int c : argset_cells(M, g[j], t, 0)) moves.insert(c);
            per.push_back(vector<int>(moves.begin(), moves.end()));
        }
        product_sets(per, out); return out;
    }
    // G5
    int x[4]; vector<int> all; for (int j = 0; j < k; j++) all.push_back(j);
    set<Tuple> g3 = oth_set(M, p, g, k, x, all);
    int bs = g3_score_scalar(M, p, g3.begin()->data(), k).first;
    int Scur = g3_score_scalar(M, p, g, k).first;
    if (bs < Scur) return g3;
    int is = 0; for (int j = 1; j < k; j++) if (M.d(g[j], p) < M.d(g[is], p)) is = j;
    vector<int> idx; for (int j = 0; j < k; j++) if (j != is) idx.push_back(j);
    for (int m : argset_cells(M, g[is], p, 0)) { x[is] = m; auto s = oth_set(M, p, g, k, x, idx); out.insert(s.begin(), s.end()); }
    return out;
}

} // namespace ref
#pragma GCC diagnostic pop
// clang-format on
