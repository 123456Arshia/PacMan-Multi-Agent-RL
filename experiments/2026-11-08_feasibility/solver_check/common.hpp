// Independent verifier: shared map / BFS utilities.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <queue>
#include <random>
#include <algorithm>
#include <array>

struct Maze {
  int R = 20, C = 29;
  std::vector<std::string> rows;
  std::vector<int> cellOf;        // r*C+c -> component index or -1
  std::vector<int> rr, cc;        // component index -> row/col
  int N = 0;
  // neighbours in order up, down, left, right (legal moves only)
  std::vector<std::array<int, 4>> nb;
  std::vector<int> deg;
  std::vector<uint16_t> dist;     // N*N BFS distances
  int pacStart = -1;

  static bool isWallVendored(char ch) { return ch == '1' || ch == '2' || ch == '3' || ch == 'g'; }

  void load(const char* path) {
    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    std::string line;
    for (int i = 0; i < R; i++) {
      std::getline(f, line);
      if ((int)line.size() < C) { fprintf(stderr, "row %d too short\n", i); exit(1); }
      rows.push_back(line.substr(0, C));
    }
    // find p
    int pr = -1, pc = -1;
    for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) if (rows[r][c] == 'p') { pr = r; pc = c; }
    auto freeAt = [&](int r, int c) { return r >= 0 && r < R && c >= 0 && c < C && !isWallVendored(rows[r][c]); };
    // flood fill component from p
    cellOf.assign(R * C, -1);
    std::queue<std::pair<int,int>> q; q.push({pr, pc}); cellOf[pr * C + pc] = 0;
    rr.push_back(pr); cc.push_back(pc);
    const int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
    while (!q.empty()) {
      auto [r, c] = q.front(); q.pop();
      for (int k = 0; k < 4; k++) {
        int r2 = r + dr[k], c2 = c + dc[k];
        if (freeAt(r2, c2) && cellOf[r2 * C + c2] < 0) {
          cellOf[r2 * C + c2] = (int)rr.size(); rr.push_back(r2); cc.push_back(c2); q.push({r2, c2});
        }
      }
    }
    // renumber in reading order for readability
    std::vector<int> order;
    for (int r = 0; r < R; r++) for (int c = 0; c < C; c++) if (cellOf[r * C + c] >= 0) order.push_back(r * C + c);
    N = (int)order.size();
    std::fill(cellOf.begin(), cellOf.end(), -1);
    rr.assign(N, 0); cc.assign(N, 0);
    for (int i = 0; i < N; i++) { cellOf[order[i]] = i; rr[i] = order[i] / C; cc[i] = order[i] % C; }
    pacStart = cellOf[pr * C + pc];
    nb.assign(N, {-1, -1, -1, -1}); deg.assign(N, 0);
    for (int i = 0; i < N; i++) {
      for (int k = 0; k < 4; k++) {
        int r2 = rr[i] + dr[k], c2 = cc[i] + dc[k];
        if (r2 >= 0 && r2 < R && c2 >= 0 && c2 < C && cellOf[r2 * C + c2] >= 0) nb[i][deg[i]++] = cellOf[r2 * C + c2];
      }
    }
    dist.assign((size_t)N * N, 0xFFFF);
    for (int s = 0; s < N; s++) {
      uint16_t* d = &dist[(size_t)s * N];
      std::queue<int> qq; qq.push(s); d[s] = 0;
      while (!qq.empty()) { int u = qq.front(); qq.pop(); for (int k = 0; k < deg[u]; k++) { int v = nb[u][k]; if (d[v] == 0xFFFF) { d[v] = d[u] + 1; qq.push(v); } } }
    }
  }
  int cell(int r, int c) const { return cellOf[r * C + c]; }
  inline int D(int a, int b) const { return dist[(size_t)a * N + b]; }
};

static inline bool capture(int p, int a, int b, int p2, int a2, int b2) {
  return p2 == a2 || p2 == b2 || (p2 == a && a2 == p) || (p2 == b && b2 == p);
}
