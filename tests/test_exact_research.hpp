// Test-only port of the research P5 code (experiments/2026-11-08_feasibility/stage0/stage0.cpp:
// compute_win_b, p5_T, p5_key, p5_mask, p5_act) on the research map representation of
// research_ref.hpp (cells numbered in BFS order from 'p'), plus small helpers shared by the
// test_exact_*.cpp files. Changes from the research code: namespace, the OpenMP pragma of
// compute_win_b is dropped (the sweep is then serial; Jacobi semantics are unchanged because
// entries set in sweep t hold t and are skipped by `w < t`), and p5_act_stream draws its ties
// from pm::Stream::uniform(cnt) instead of rint(rng, cnt) so that its choices can be compared
// draw for draw with the production policy.
#pragma once

#include "harness.hpp"
#include "research_ref.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"

#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

// clang-format off
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#pragma GCC diagnostic ignored "-Wsign-compare"
namespace ref {

struct Win {
    int n = 0; vector<uint16_t> w; int sweeps = 0; double secs = 0;
    inline size_t id(int p, int a, int b) const { if (a > b) swap(a, b); return ((size_t)p * n + a) * n + b; }
    inline int at(int p, int a, int b) const { return w[id(p, a, b)]; }
};
inline Win compute_win_b(const Map& M) {
    Win W; int n = M.n; W.n = n; auto T0 = chrono::steady_clock::now();
    size_t N = (size_t)n * n * n; W.w.assign(N, 0); int t = 0; long ch = 1;
    auto& win = W.w;
    while (ch) { t++; ch = 0;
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

static const int TINF = 1 << 20;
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
inline unsigned p5_mask(const Map& M, const Win& W, int p, const int* g) {
    const auto& O = M.po[p]; long long best = LLONG_MIN; unsigned mask = 0;
    for (int i = 0; i < (int)O.size(); i++) { long long kx = p5_key(M, W, p, g, O[i]);
        if (kx > best) { best = kx; mask = 1u << i; } else if (kx == best) mask |= 1u << i; }
    return mask;
}
inline int p5_act(const Map& M, const Win& W, int p, const int* g, RNG& rng) {
    const auto& O = M.po[p]; long long best = LLONG_MIN; int cnt = 0, choice = p;
    for (int i = 0; i < (int)O.size(); i++) { long long kx = p5_key(M, W, p, g, O[i]);
        if (kx > best) { best = kx; cnt = 1; choice = O[i]; } else if (kx == best) { cnt++; if (rint(rng, cnt) == 0) choice = O[i]; } }
    return choice;
}
// p5_act with the tie draw rint(rng, cnt) replaced by pm::Stream::uniform(cnt).
inline int p5_act_stream(const Map& M, const Win& W, int p, const int* g, pm::Stream& rng) {
    const auto& O = M.po[p]; long long best = LLONG_MIN; int cnt = 0, choice = p;
    for (int i = 0; i < (int)O.size(); i++) { long long kx = p5_key(M, W, p, g, O[i]);
        if (kx > best) { best = kx; cnt = 1; choice = O[i]; } else if (kx == best) { cnt++; if (rng.uniform(cnt) == 0) choice = O[i]; } }
    return choice;
}

} // namespace ref
#pragma GCC diagnostic pop
// clang-format on

namespace pm::test {

// Cell-id translation between the research map (BFS order) and pm::Maze (row-major order).
struct IdMap {
    std::vector<int> to_ref, to_pm;
    IdMap(const pm::Maze& m, const ref::Map& r) : to_ref(m.n(), -1), to_pm(r.n, -1) {
        for (int c = 0; c < r.n; c++) {
            const int x = m.cell_of(r.rr[c], r.cc[c]);
            to_pm[c] = x;
            if (x >= 0) to_ref[x] = c;
        }
    }
};

// Dir of a research option index i at research cell p (STAY first, then U, D, L, R legal).
inline int ref_option_dir(const ref::Map& r, int p, int i) {
    const int o = r.po[p][i];
    if (o == p) return pm::STAY;
    const int dr = r.rr[o] - r.rr[p], dc = r.cc[o] - r.cc[p];
    if (dr == -1) return pm::UP;
    if (dr == 1) return pm::DOWN;
    if (dc == -1) return pm::LEFT;
    return pm::RIGHT;
}

inline uint8_t ref_mask_to_dirs(const ref::Map& r, int p, unsigned mask) {
    uint8_t out = 0;
    for (int i = 0; i < static_cast<int>(r.po[p].size()); i++)
        if (mask >> i & 1) out = static_cast<uint8_t>(out | (1u << ref_option_dir(r, p, i)));
    return out;
}

// A research CSV: header names and rows of string fields.
struct Csv {
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> rows;
    int col(const std::string& name) const {
        for (size_t i = 0; i < header.size(); i++)
            if (header[i] == name) return static_cast<int>(i);
        throw std::runtime_error("csv: no column " + name);
    }
    // Rows whose leading fields equal `keys`.
    std::vector<const std::vector<std::string>*>
    select(const std::vector<std::string>& keys) const {
        std::vector<const std::vector<std::string>*> out;
        for (const auto& r : rows) {
            bool ok = r.size() >= keys.size();
            for (size_t i = 0; ok && i < keys.size(); i++)
                ok = r[i] == keys[i];
            if (ok) out.push_back(&r);
        }
        return out;
    }
    double num(const std::vector<std::string>& row, const std::string& name) const {
        return std::stod(row.at(col(name)));
    }
};

inline Csv read_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    Csv c;
    std::string line;
    bool first = true;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::vector<std::string> fields;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, ','))
            fields.push_back(tok);
        if (first) {
            c.header = fields;
            first = false;
        } else {
            c.rows.push_back(fields);
        }
    }
    return c;
}

inline std::string stage0_path(const std::string& file) {
    return data_path("experiments/2026-11-08_feasibility/stage0/" + file);
}

// Relative-or-absolute closeness for values printed with %.3e.
inline bool close_sci(double a, double printed) {
    return std::fabs(a - printed) <= 5.01e-4 * std::fabs(printed) + 1e-300 ||
           (printed == 0.0 && a == 0.0);
}

inline bool slow_enabled() {
    const char* v = std::getenv("PM_RUN_SLOW");
    return v && std::string(v) == "1";
}

} // namespace pm::test
