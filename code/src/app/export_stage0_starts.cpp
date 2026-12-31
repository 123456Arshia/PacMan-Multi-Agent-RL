// The functions in the anonymous namespace are copied verbatim (minus fields this exporter does
// not need) from experiments/2026-11-08_feasibility/heuristics/sim.cpp: Map, load, rint and
// sample_start. Do not reformat or "fix" them: the validation start set depends on their exact
// sequence of std::mt19937_64 / std::uniform_int_distribution calls and on the research cell order.
#include "export_stage0_starts.hpp"

// clang-format off
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pm::stage0 {

namespace {
using namespace std;

static const int R = 20, C = 29;
using RNG = mt19937_64;

struct Map {
    string name;
    int n = 0, S = 0;                 // cells, padded stride (multiple of 32)
    vector<int> rr, cc;
    vector<vector<int>> gl;           // ghost legal moves (neighbour cells), order U,D,L,R
    vector<uint8_t> D;                // n x S all-pairs BFS distances, pad = 255
    inline int d(int a, int b) const { return D[(size_t)a * S + b]; }
};

Map load(const string& dir, const string& name) {
    Map m; m.name = name;
    string path = dir + "/" + name + ".txt";
    ifstream f(path); if (!f) throw runtime_error("cannot open " + path);
    vector<string> g; string s;
    while ((int)g.size() < R && getline(f, s)) g.push_back(s);
    if ((int)g.size() != R) throw runtime_error("short map");
    for (auto& x : g) if ((int)x.size() < C) throw runtime_error("short row");
    bool vend = (name == "vendored");
    auto wall = [&](int r, int c) { if (r < 0 || r >= R || c < 0 || c >= C) return true; char ch = g[r][c];
        if (ch == '1') return true; if (vend && (ch == '2' || ch == '3' || ch == 'g')) return true; return false; };
    int pr = -1, pc = -1;
    for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) { if (g[r][c] == 'p') { pr = r; pc = c; } }
    // component containing p
    vector<int> id(R * C, -1);
    if (pr < 0) throw runtime_error("no p");
    deque<pair<int,int>> q{{pr, pc}}; id[pr * C + pc] = 0; m.rr.push_back(pr); m.cc.push_back(pc);
    int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
    while (!q.empty()) { auto [r, c] = q.front(); q.pop_front();
        for (int k = 0; k < 4; k++) { int a = r + dr[k], b = c + dc[k]; if (wall(a, b) || id[a * C + b] >= 0) continue;
            id[a * C + b] = m.rr.size(); m.rr.push_back(a); m.cc.push_back(b); q.push_back({a, b}); } }
    m.n = m.rr.size(); m.S = (m.n + 31) / 32 * 32;
    m.gl.assign(m.n, {});
    for (int i = 0; i < m.n; i++) {
        for (int k = 0; k < 4; k++) { int a = m.rr[i] + dr[k], b = m.cc[i] + dc[k]; if (wall(a, b)) continue; int j = id[a * C + b]; m.gl[i].push_back(j); } }
    m.D.assign((size_t)m.n * m.S, 255);
    for (int s0 = 0; s0 < m.n; s0++) { uint8_t* D = &m.D[(size_t)s0 * m.S]; vector<int> qq{s0}; D[s0] = 0;
        for (size_t h = 0; h < qq.size(); h++) { int u = qq[h]; for (int v : m.gl[u]) if (D[v] == 255) { D[v] = D[u] + 1; qq.push_back(v); } } }
    return m;
}

static inline int rint(RNG& rng, int n) { return uniform_int_distribution<int>(0, n - 1)(rng); }

void sample_start(const Map& M, int k, RNG& rng, int& p, int* g) {
    while (true) { p = rint(rng, M.n); bool ok = true; for (int j = 0; j < k; j++) { g[j] = rint(rng, M.n); if (M.d(p, g[j]) < 8) ok = false; } if (ok) return; }
}

} // namespace

std::vector<RcTuple> export_stage0_starts(const std::string& map_dir, const std::string& name,
                                          int k, int count) {
    if (k < 1 || k > 4) throw std::invalid_argument("export_stage0_starts: k out of range");
    const Map M = load(map_dir, name);
    std::vector<RcTuple> out;
    for (int e = 0; e < count; e++) {
        RNG rng(e); int p, g[4]; sample_start(M, k, rng, p, g);
        RcTuple t{M.rr[p], M.cc[p]};
        for (int j = 0; j < k; j++) { t.push_back(M.rr[g[j]]); t.push_back(M.cc[g[j]]); }
        out.push_back(t);
    }
    return out;
}

} // namespace pm::stage0
// clang-format on
