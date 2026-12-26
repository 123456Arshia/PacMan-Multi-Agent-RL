// Exact finite-horizon DP for k=2 vs P3 flee-bfs:
//   mode ropt : R-opt(P3) optimal ghost policy, V_h(s) = max_{G'} sum_{p'} piP3(p'|s) [cap ? 1 : V_{h-1}(p',G')]
//   mode g2   : policy evaluation of G2 bfs-greedy vs P3
//   mode g3   : policy evaluation of G3 voronoi-team vs P3
//   mode sim  : Monte-Carlo simulation (protocol R, 500 episodes, H=500) of G2 and G3 vs P3
// Also mode verify : Bellman re-check of the k=2 order(a) game times written by game.cpp.
#include "common.hpp"
#include <omp.h>
#include <cstring>
#include <cmath>

static const char* MAP = "/home/user/Dqn/third_party/qt-pac-man/game_objects/map_objects/map.txt";
static const char* DIR = "/tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf2_solver_check/";
Maze m; int N; size_t NN, S;
inline size_t idx(int p, int a, int b) { return (size_t)p * NN + (size_t)a * N + b; }

// P3 options: option o = 0 STAY, 1..deg = nb[p][o-1]
inline int popt(int p, int o) { return o == 0 ? p : m.nb[p][o - 1]; }
inline uint8_t p3mask(int p, int a, int b) {
  int best = -1; uint8_t mask = 0;
  for (int o = 0; o <= m.deg[p]; o++) { int c = popt(p, o); int sc = std::min(m.D(c, a), m.D(c, b));
    if (sc > best) { best = sc; mask = (uint8_t)(1u << o); } else if (sc == best) mask |= (uint8_t)(1u << o); }
  return mask;
}
std::vector<uint16_t> SZ;   // |S|(p, a', b')
void buildSZ() {
  SZ.assign(S, 0);
#pragma omp parallel for schedule(dynamic, 1)
  for (int p = 0; p < N; p++) {
    const uint16_t* dp = &m.dist[(size_t)p * N];
    std::vector<uint16_t> mn(N);
    for (int a = 0; a < N; a++) { const uint16_t* da = &m.dist[(size_t)a * N];
      for (int b = 0; b < N; b++) { const uint16_t* db = &m.dist[(size_t)b * N]; int cnt = 0;
        for (int c = 0; c < N; c++) { uint16_t q = da[c] < db[c] ? da[c] : db[c]; cnt += dp[c] < q; }
        SZ[idx(p, a, b)] = (uint16_t)cnt; } }
  }
}
// G3 joint move set at state s: bit (i*4+j) for a'=nb[a][i], b'=nb[b][j]
inline uint16_t g3mask(int p, int a, int b) {
  int bs = 1 << 30, bsum = 1 << 30; uint16_t mask = 0;
  for (int i = 0; i < m.deg[a]; i++) { int a2 = m.nb[a][i];
    for (int j = 0; j < m.deg[b]; j++) { int b2 = m.nb[b][j];
      int s = SZ[idx(p, a2, b2)], sum = m.D(a2, p) + m.D(b2, p);
      if (s < bs || (s == bs && sum < bsum)) { bs = s; bsum = sum; mask = (uint16_t)(1u << (i * 4 + j)); }
      else if (s == bs && sum == bsum) mask |= (uint16_t)(1u << (i * 4 + j)); } }
  return mask;
}
inline uint8_t g2set(int g, int p) { uint8_t mk = 0; int d = m.D(g, p);
  for (int i = 0; i < m.deg[g]; i++) if (m.D(m.nb[g][i], p) == d - 1) mk |= (uint8_t)(1u << i); return mk; }

void sampleStart(std::mt19937_64& rng, int& p, int& a, int& b) {
  std::uniform_int_distribution<int> U(0, N - 1);
  while (true) { p = U(rng); a = U(rng); b = U(rng); if (m.D(p, a) >= 8 && m.D(p, b) >= 8) return; }
}
static int pickBit(uint32_t mask, std::mt19937_64& rng) {
  int cnt = __builtin_popcount(mask); int k = 0;
  if (cnt > 1) k = std::uniform_int_distribution<int>(0, cnt - 1)(rng);
  for (int i = 0; i < 32; i++) if (mask >> i & 1) { if (k == 0) return i; k--; }
  return -1;
}

int main(int argc, char** argv) {
  std::string mode = argc > 1 ? argv[1] : "ropt";
  m.load(MAP); N = m.N; NN = (size_t)N * N; S = NN * N;
  const int G0 = m.cell(7, 12), G1 = m.cell(7, 13), P0 = m.pacStart;
  // protocol-R start list for seeds
  std::vector<std::array<int, 3>> seeds(500);
  for (int i = 0; i < 500; i++) { std::mt19937_64 rng(i); sampleStart(rng, seeds[i][0], seeds[i][1], seeds[i][2]); }
  double t0 = omp_get_wtime();

  if (mode == "verify") {
    std::vector<uint16_t> T(S); FILE* f = fopen((std::string(DIR) + "game_k2a_T.bin").c_str(), "rb"); fread(T.data(), 2, S, f); fclose(f);
    long bad = 0, checked = 0;
#pragma omp parallel for reduction(+ : bad, checked)
    for (int p = 0; p < N; p++) for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) { if (a == p || b == p) continue;
      int best = 1 << 30;
      for (int i = 0; i < m.deg[a]; i++) for (int j = 0; j < m.deg[b]; j++) { int a2 = m.nb[a][i], b2 = m.nb[b][j]; int worst = 0;
        for (int o = 0; o <= m.deg[p]; o++) { int p2 = popt(p, o); int v = capture(p, a, b, p2, a2, b2) ? 1 : (T[idx(p2, a2, b2)] == 0xFFFF ? (1 << 29) : 1 + T[idx(p2, a2, b2)]);
          worst = std::max(worst, v); }
        best = std::min(best, worst); }
      checked++; if (best != T[idx(p, a, b)]) bad++; }
    printf("verify order(a) Bellman: checked %ld states, mismatches %ld\n", checked, bad);
    return 0;
  }

  if (mode == "sim") {
    buildSZ(); printf("SZ built %.1fs\n", omp_get_wtime() - t0);
    for (int gp = 2; gp <= 3; gp++) {
      int cap500 = 0, cap200 = 0; double sumT = 0; std::vector<int> times;
      for (int ep = 0; ep < 500; ep++) {
        std::mt19937_64 rng(ep); int p, a, b; sampleStart(rng, p, a, b);
        int tcap = -1;
        for (int t = 1; t <= 500; t++) {
          int a2, b2;
          if (gp == 2) { a2 = m.nb[a][pickBit(g2set(a, p), rng)]; b2 = m.nb[b][pickBit(g2set(b, p), rng)]; }
          else { int k = pickBit(g3mask(p, a, b), rng); a2 = m.nb[a][k / 4]; b2 = m.nb[b][k % 4]; }
          int p2 = popt(p, pickBit(p3mask(p, a, b), rng));
          bool c = capture(p, a, b, p2, a2, b2);
          p = p2; a = a2; b = b2;
          if (c) { tcap = t; break; }
        }
        if (tcap > 0) { cap500++; if (tcap <= 200) cap200++; sumT += tcap; times.push_back(tcap); }
      }
      std::sort(times.begin(), times.end());
      printf("SIM G%d vs P3 k=2 protocol R 500 eps: captured within 500: %d/500 = %.4f ; within 200: %d/500 = %.4f ; mean capture step (captured eps) %.2f median %d\n",
             gp, cap500, cap500 / 500.0, cap200, cap200 / 500.0, times.empty() ? 0 : sumT / times.size(), times.empty() ? -1 : times[times.size() / 2]);
    }
    return 0;
  }

  bool fine = mode.size() > 5 && mode.substr(mode.size()-5) == "_fine"; if (fine) mode = mode.substr(0, mode.size()-5);
  int H = fine ? 100 : 500;
  if (mode == "g3") { buildSZ(); printf("SZ built %.1fs\n", omp_get_wtime() - t0); }
  std::vector<uint8_t> PM(S, 0); std::vector<uint16_t> GM;
  if (mode == "g3") GM.assign(S, 0);
#pragma omp parallel for
  for (int p = 0; p < N; p++) for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) { if (a == p || b == p) continue;
    PM[idx(p, a, b)] = p3mask(p, a, b); if (mode == "g3") GM[idx(p, a, b)] = g3mask(p, a, b); }
  if (mode == "g3") { SZ.clear(); SZ.shrink_to_fit(); }
  // G3 tie statistics
  if (mode == "g3") { long multi = 0, tot = 0; for (size_t s = 0; s < S; s++) if (GM[s]) { tot++; if (__builtin_popcount(GM[s]) > 1) multi++; }
    printf("G3: states with >1 tied joint move: %ld / %ld\n", multi, tot); }
  std::vector<double> V(S, 0.0), W(S, 0.0);
  // protocol-R set
  long nR = 0; for (int p = 0; p < N; p++) for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) if (m.D(p, a) >= 8 && m.D(p, b) >= 8) nR++;
  printf("mode %s: N=%d states=%zu protocolR tuples=%ld\n", mode.c_str(), N, S, nR); fflush(stdout);
  for (int h = 1; h <= H; h++) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < N; p++) {
      for (int a = 0; a < N; a++) { if (a == p) continue;
        for (int b = 0; b < N; b++) { if (b == p) continue;
          size_t s = idx(p, a, b); uint8_t pm = PM[s]; int np = __builtin_popcount(pm);
          int pos[5]; int k = 0; for (int o = 0; o < 5; o++) if (pm >> o & 1) pos[k++] = popt(p, o);
          auto q = [&](int a2, int b2) { double acc = 0; for (int j = 0; j < np; j++) { int p2 = pos[j];
              acc += capture(p, a, b, p2, a2, b2) ? 1.0 : V[idx(p2, a2, b2)]; } return acc / np; };
          double val;
          if (mode == "ropt") { val = 0; for (int i = 0; i < m.deg[a]; i++) for (int j = 0; j < m.deg[b]; j++) val = std::max(val, q(m.nb[a][i], m.nb[b][j])); }
          else if (mode == "g2") { uint8_t A = g2set(a, p), B = g2set(b, p); int na = __builtin_popcount(A), nb_ = __builtin_popcount(B); val = 0;
            for (int i = 0; i < m.deg[a]; i++) if (A >> i & 1) for (int j = 0; j < m.deg[b]; j++) if (B >> j & 1) val += q(m.nb[a][i], m.nb[b][j]);
            val /= (double)(na * nb_); }
          else { uint16_t gm = GM[s]; int ng = __builtin_popcount(gm); val = 0;
            for (int bit = 0; bit < 16; bit++) if (gm >> bit & 1) val += q(m.nb[a][bit / 4], m.nb[b][bit % 4]); val /= ng; }
          W[s] = val; } } }
    std::swap(V, W);
    if (h == 200 || h == 500 || h % 50 == 0 || (fine && (h % 5 == 0 || h <= 10))) {
      double sumR = 0;
#pragma omp parallel for reduction(+ : sumR)
      for (int p = 0; p < N; p++) for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) if (m.D(p, a) >= 8 && m.D(p, b) >= 8) sumR += V[idx(p, a, b)];
      double s200 = 0, s500 = 0; for (int i = 0; i < 500; i++) { double v = V[idx(seeds[i][0], seeds[i][1], seeds[i][2])]; if (i < 200) s200 += v; s500 += v; }
      // min over protocol-R
      long one = 0;
#pragma omp parallel for reduction(+ : one)
      for (int p = 0; p < N; p++) for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) if (m.D(p, a) >= 8 && m.D(p, b) >= 8 && V[idx(p, a, b)] >= 1.0 - 1e-12) one++;
      printf("  frac protocolR with V>=1-1e-12: %.6f\n", (double)one / nR);
      double mnR = 1; for (int p = 0; p < N; p++) for (int a = 0; a < N; a++) for (int b = 0; b < N; b++) if (m.D(p, a) >= 8 && m.D(p, b) >= 8) mnR = std::min(mnR, V[idx(p, a, b)]);
      printf("[%s] H=%d default=%.10f protocolR_exact_mean=%.10f protocolR_min=%.10f seeds0-199_mean=%.10f seeds0-499_mean=%.10f (%.0fs)\n",
             mode.c_str(), h, V[idx(P0, G0, G1)], sumR / nR, mnR, s200 / 200, s500 / 500, omp_get_wtime() - t0);
      fflush(stdout);
    }
  }
  return 0;
}
