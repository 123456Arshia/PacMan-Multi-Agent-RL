// R-game: worst-case forced-capture analysis (attractor computation) for k=1 and k=2 ghosts.
// Order (a): ghosts commit joint move first, Pac-Man sees it and replies.
//   s in W_t  iff  exists G'  forall p' : capture(s,p',G') or (p',G') in W_{t-1}
// Order (b): Pac-Man commits first, ghosts see it.
//   s in W_t  iff  forall p'  exists G' : capture(s,p',G') or (p',G') in W_{t-1}
// T[s] = least t with s in W_t = optimal forced capture time (ghosts minimise, Pac-Man maximises).
#include "common.hpp"
#include <omp.h>
#include <cstring>

static const char* MAP = "/home/user/Dqn/third_party/qt-pac-man/game_objects/map_objects/map.txt";
static const uint16_t INF = 0xFFFF;

int main(int argc, char** argv) {
  Maze m; m.load(MAP);
  const int N = m.N;
  printf("N=%d pacStart=(%d,%d)\n", N, m.rr[m.pacStart], m.cc[m.pacStart]);
  int dead = 0; for (int i = 0; i < N; i++) if (m.deg[i] == 1) dead++;
  printf("dead-end cells=%d\n", dead);
  int g0 = m.cell(7, 12), g1 = m.cell(7, 13);
  printf("default ghosts idx %d %d; d(p,g0)=%d d(p,g1)=%d\n", g0, g1, m.D(m.pacStart, g0), m.D(m.pacStart, g1));

  // ---------------- k = 1 ----------------
  for (int order = 0; order < 2; order++) {
    std::vector<uint16_t> T((size_t)N * N, INF);
    for (int t = 1;; t++) {
      long added = 0;
      for (int p = 0; p < N; p++) for (int a = 0; a < N; a++) {
        if (p == a) continue;
        size_t s = (size_t)p * N + a; if (T[s] != INF) continue;
        int po[5]; int np = 0; po[np++] = p; for (int k = 0; k < m.deg[p]; k++) po[np++] = m.nb[p][k];
        bool win;
        if (order == 0) {
          win = false;
          for (int i = 0; i < m.deg[a] && !win; i++) {
            int a2 = m.nb[a][i]; bool all = true;
            for (int j = 0; j < np && all; j++) { int p2 = po[j];
              bool cap = (p2 == a2) || (p2 == a && a2 == p);
              if (!cap && !(T[(size_t)p2 * N + a2] < t)) all = false; }
            if (all) win = true;
          }
        } else {
          win = true;
          for (int j = 0; j < np && win; j++) { int p2 = po[j]; bool ex = false;
            for (int i = 0; i < m.deg[a] && !ex; i++) { int a2 = m.nb[a][i];
              bool cap = (p2 == a2) || (p2 == a && a2 == p);
              if (cap || T[(size_t)p2 * N + a2] < t) ex = true; }
            if (!ex) win = false; }
        }
        if (win) { T[s] = t; added++; }
      }
      if (!added) break;
    }
    long all = 0, f = 0, rs = 0, rf = 0; int mx = 0; double sm = 0, rsm = 0; int rmx = 0;
    for (int p = 0; p < N; p++) for (int a = 0; a < N; a++) { if (p == a) continue; all++;
      uint16_t v = T[(size_t)p * N + a]; if (v != INF) { f++; sm += v; mx = std::max(mx, (int)v); }
      if (m.D(p, a) >= 8) { rs++; if (v != INF) { rf++; rsm += v; rmx = std::max(rmx, (int)v); } } }
    printf("k=1 order(%c): all non-terminal states %ld forcing %ld (%.6f) max %d mean %.4f | protocol-R starts %ld forcing %ld (%.6f) max %d mean %.4f | default start T=%d\n",
           order ? 'b' : 'a', all, f, (double)f / all, mx, f ? sm / f : 0.0, rs, rf, (double)rf / rs, rmx, rf ? rsm / rf : 0.0,
           T[(size_t)m.pacStart * N + g0] == INF ? -1 : T[(size_t)m.pacStart * N + g0]);
    fflush(stdout);
  }

  // ---------------- k = 2 ----------------
  const size_t NN = (size_t)N * N, S = NN * N;
  for (int order = 0; order < 2; order++) {
    std::vector<uint16_t> T(S, INF);
    double t0 = omp_get_wtime();
    int t;
    for (t = 1;; t++) {
      long added = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : added)
      for (int p = 0; p < N; p++) {
        int po[5]; int np = 0; po[np++] = p; for (int k = 0; k < m.deg[p]; k++) po[np++] = m.nb[p][k];
        for (int a = 0; a < N; a++) { if (a == p) continue;
          for (int b = 0; b < N; b++) { if (b == p) continue;
            size_t s = (size_t)p * NN + (size_t)a * N + b; if (T[s] != INF) continue;
            bool win;
            if (order == 0) {
              win = false;
              for (int i = 0; i < m.deg[a] && !win; i++) { int a2 = m.nb[a][i];
                for (int j2 = 0; j2 < m.deg[b] && !win; j2++) { int b2 = m.nb[b][j2]; bool all = true;
                  for (int j = 0; j < np && all; j++) { int p2 = po[j];
                    if (!capture(p, a, b, p2, a2, b2) && !(T[(size_t)p2 * NN + (size_t)a2 * N + b2] < t)) all = false; }
                  if (all) win = true; } }
            } else {
              win = true;
              for (int j = 0; j < np && win; j++) { int p2 = po[j]; bool ex = false;
                for (int i = 0; i < m.deg[a] && !ex; i++) { int a2 = m.nb[a][i];
                  for (int j2 = 0; j2 < m.deg[b] && !ex; j2++) { int b2 = m.nb[b][j2];
                    if (capture(p, a, b, p2, a2, b2) || T[(size_t)p2 * NN + (size_t)a2 * N + b2] < t) ex = true; } }
                if (!ex) win = false; }
            }
            if (win) { T[s] = (uint16_t)t; added++; }
          } } }
      if (t % 10 == 0) { printf("  order %c iter %d added %ld (%.1fs)\n", order ? 'b' : 'a', t, added, omp_get_wtime() - t0); fflush(stdout); }
      if (!added) break;
    }
    long all = 0, f = 0, rs = 0, rf = 0; int mx = 0, rmx = 0; double sm = 0, rsm = 0;
    std::vector<long> hist(1024, 0);
    for (int p = 0; p < N; p++) for (int a = 0; a < N; a++) { if (a == p) continue; for (int b = 0; b < N; b++) { if (b == p) continue;
      all++; uint16_t v = T[(size_t)p * NN + (size_t)a * N + b];
      if (v != INF) { f++; sm += v; mx = std::max(mx, (int)v); }
      if (m.D(p, a) >= 8 && m.D(p, b) >= 8) { rs++; if (v != INF) { rf++; rsm += v; rmx = std::max(rmx, (int)v); hist[std::min<int>(v,1023)]++; } } } }
    uint16_t dv = T[(size_t)m.pacStart * NN + (size_t)g0 * N + g1];
    printf("k=2 order(%c) [%d iterations, %.1fs]: all non-terminal ordered states %ld forcing %ld (%.6f) max %d mean %.4f | protocol-R ordered starts %ld forcing %ld (%.6f) max %d mean %.4f | default start T=%d\n",
           order ? 'b' : 'a', t, omp_get_wtime() - t0, all, f, (double)f / all, mx, f ? sm / f : 0.0, rs, rf, (double)rf / rs, rmx, rf ? rsm / rf : 0.0, dv == INF ? -1 : dv);
    // median over protocol-R starts
    long acc = 0; int med = -1; for (int i = 0; i < 1024; i++) { acc += hist[i]; if (acc * 2 >= rf && med < 0) med = i; }
    printf("  protocol-R forcing-start median T=%d\n", med);
    // which pac cells are non-forcing for every ghost pair? report count of non-forcing states by pac cell (top)
    if (order == 0) {
      FILE* fo = fopen("/tmp/claude-0/-home-user-Dqn/dd0e8b6f-c812-5319-8593-aca13ddb7306/scratchpad/wf2_solver_check/game_k2a_T.bin", "wb");
      fwrite(T.data(), 2, S, fo); fclose(fo);
    }
    fflush(stdout);
  }
  return 0;
}
