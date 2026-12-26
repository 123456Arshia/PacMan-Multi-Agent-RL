// Exact solver for the multi-ghost pursuit contract (wf2).
//   R-game : retrograde / attractor analysis, k = 1, 2, information orders
//            (a) ghosts commit first (Pac-Man sees ghost move) and
//            (b) Pac-Man commits first (ghosts see Pac-Man move).
//   R-opt  : finite-horizon DP, optimal joint ghost policy vs a KNOWN
//            memoryless Pac-Man policy (P0, P1, P3, P4), maximising
//            P(capture within H).
// Build: g++ -std=c++20 -O2 -march=native -fopenmp solver.cpp -o solver
//
// Usage: solver MAP NAME VENDORED(0/1) TASKS [H2LIST] [DUMPPREFIX]
//   TASKS: comma list of g1,g2,m1,m2   (game k=1, game k=2, mdp k=1, mdp k=2)
//          optionally m2:P1|P3|P4 subsets via env POLICIES (default "1,3,4")
//   H2LIST: horizons for k=2 MDP (default "200"); k=1 always uses 200,500
//   DUMPPREFIX: if given, dump full tables (for validation on tiny maps)
#include <bits/stdc++.h>
#include <omp.h>
#ifndef REAL
#define REAL double  // k=2 value type (survival probabilities)
#endif
using namespace std;

static double now() {
  return chrono::duration<double>(chrono::steady_clock::now().time_since_epoch()).count();
}

struct Map {
  int R = 0, C = 0, n = 0;
  vector<string> g;
  vector<int> idOf;      // R*C -> cell id or -1
  vector<int> rr, cc;    // cell -> row/col
  vector<array<int, 4>> nb;  // ghost legal moves (order up, down, left, right)
  vector<int> deg;
  vector<array<int, 5>> cn;  // Pac-Man options: STAY first, then legal moves
  vector<int> cdeg;
  vector<uint16_t> D;  // BFS distance n*n
  int pstart = -1;
  vector<int> gstarts;
  int d(int a, int b) const { return D[(size_t)a * n + b]; }
};

static Map load_map(const string& path, bool vendored) {
  Map m;
  ifstream f(path);
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
  string line;
  while ((int)m.g.size() < 20 && getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    m.g.push_back(line);
  }
  m.R = m.g.size();
  for (auto& s : m.g) m.C = max<int>(m.C, s.size());
  if (m.R == 20 && m.C > 29) m.C = 29;  // contract: 20 x 29
  auto ch = [&](int r, int c) -> char {
    if (r < 0 || r >= m.R || c < 0 || c >= m.C || c >= (int)m.g[r].size()) return '1';
    return m.g[r][c];
  };
  auto wall = [&](int r, int c) {
    char x = ch(r, c);
    if (x == '1') return true;
    if (vendored && (x == '2' || x == '3' || x == 'g')) return true;
    return false;
  };
  // components
  vector<int> comp(m.R * m.C, -1);
  int ncomp = 0;
  vector<int> csize;
  for (int r = 0; r < m.R; r++)
    for (int c = 0; c < m.C; c++) {
      if (wall(r, c) || comp[r * m.C + c] >= 0) continue;
      int id = ncomp++;
      int sz = 0;
      deque<int> q{r * m.C + c};
      comp[r * m.C + c] = id;
      while (!q.empty()) {
        int x = q.front(); q.pop_front(); sz++;
        int xr = x / m.C, xc = x % m.C;
        const int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
        for (int k = 0; k < 4; k++) {
          int nr = xr + dr[k], nc = xc + dc[k];
          if (wall(nr, nc)) continue;
          int y = nr * m.C + nc;
          if (comp[y] < 0) { comp[y] = id; q.push_back(y); }
        }
      }
      csize.push_back(sz);
    }
  int pr = -1, pc = -1;
  for (int r = 0; r < m.R && pr < 0; r++)
    for (int c = 0; c < m.C; c++)
      if (ch(r, c) == 'p') { pr = r; pc = c; break; }
  int keep;
  if (pr >= 0) keep = comp[pr * m.C + pc];
  else keep = max_element(csize.begin(), csize.end()) - csize.begin();
  m.idOf.assign(m.R * m.C, -1);
  for (int r = 0; r < m.R; r++)
    for (int c = 0; c < m.C; c++)
      if (comp[r * m.C + c] == keep) {
        m.idOf[r * m.C + c] = m.n++;
        m.rr.push_back(r); m.cc.push_back(c);
      }
  m.nb.resize(m.n); m.deg.assign(m.n, 0); m.cn.resize(m.n); m.cdeg.assign(m.n, 0);
  for (int i = 0; i < m.n; i++) {
    const int dr[4] = {-1, 1, 0, 0}, dc[4] = {0, 0, -1, 1};
    m.cn[i][m.cdeg[i]++] = i;  // STAY
    for (int k = 0; k < 4; k++) {
      int nr = m.rr[i] + dr[k], nc = m.cc[i] + dc[k];
      if (wall(nr, nc)) continue;
      int j = m.idOf[nr * m.C + nc];
      m.nb[i][m.deg[i]++] = j;
      m.cn[i][m.cdeg[i]++] = j;
    }
    if (m.deg[i] == 0) { fprintf(stderr, "isolated cell\n"); exit(1); }
  }
  m.D.assign((size_t)m.n * m.n, 65535);
  for (int s = 0; s < m.n; s++) {
    uint16_t* Ds = &m.D[(size_t)s * m.n];
    deque<int> q{s};
    Ds[s] = 0;
    while (!q.empty()) {
      int x = q.front(); q.pop_front();
      for (int k = 0; k < m.deg[x]; k++) {
        int y = m.nb[x][k];
        if (Ds[y] == 65535) { Ds[y] = Ds[x] + 1; q.push_back(y); }
      }
    }
  }
  if (pr >= 0) m.pstart = m.idOf[pr * m.C + pc];
  if (vendored) {
    int gs[4][2] = {{7, 12}, {7, 13}, {7, 15}, {7, 16}};
    for (auto& x : gs) m.gstarts.push_back(m.idOf[x[0] * m.C + x[1]]);
  } else {
    for (int r = 0; r < m.R; r++)
      for (int c = 0; c < m.C; c++)
        if (ch(r, c) == 'G') m.gstarts.push_back(m.idOf[r * m.C + c]);
  }
  for (int x : m.gstarts)
    if (x < 0) { fprintf(stderr, "ghost start outside component\n"); exit(1); }
  return m;
}

// ---------------- random-start protocol R ----------------
// Episode i: std::mt19937_64 seeded with i. Uniform integer in [0,n) by
// rejection: draw x until x < 2^64 - (2^64 mod n), return x mod n.
// Draw Pac-Man cell, then ghost 1..k cells; if any ghost has BFS distance < 8
// to Pac-Man, redraw the WHOLE tuple (so the start distribution is uniform over
// valid tuples).
static uint64_t unif(mt19937_64& r, uint64_t n) {
  uint64_t lim = UINT64_MAX - (UINT64_MAX % n + 1) % n;  // largest multiple-1
  // accept x <= lim where (lim+1) is a multiple of n
  uint64_t x;
  do { x = r(); } while (x > lim);
  return x % n;
}
static int MIND = 8;
static const vector<int> CURVE = {5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 80, 90, 100, 125, 150, 175, 200, 250, 300, 400, 500};  // protocol min BFS distance (8; overridable via env MIND for tiny validation maps)
static vector<int> sample_start(const Map& m, int k, uint64_t seed) {
  mt19937_64 r(seed);
  while (true) {
    vector<int> s(k + 1);
    for (int i = 0; i <= k; i++) s[i] = (int)unif(r, m.n);
    bool ok = true;
    for (int i = 1; i <= k; i++) if (m.d(s[0], s[i]) < MIND) ok = false;
    if (ok) return s;
  }
}

// ---------------- Pac-Man policies ----------------
// Returns number of options; fills opt[] (cells) and pr[] (probabilities).
// pol: 0 stationary, 1 random, 2 flee-geo, 3 flee-bfs, 4 flee-look.
struct PolCtx {
  const Map* m;
  vector<int16_t> M;  // M[o*n+g] = min_{a in N(g)} D(o,a)   (for P4)
};
static inline int policy_dist(const PolCtx& P, int pol, int p, const int* gh, int k,
                              int* opt, float* pr) {
  const Map& m = *P.m;
  int nopt = m.cdeg[p];
  if (pol == 0) { opt[0] = p; pr[0] = 1.f; return 1; }
  if (pol == 1) {
    for (int j = 0; j < nopt; j++) { opt[j] = m.cn[p][j]; pr[j] = 1.f / nopt; }
    return nopt;
  }
  int sc[5];
  int best = INT_MIN;
  for (int j = 0; j < nopt; j++) {
    int o = m.cn[p][j];
    int s = INT_MAX;
    if (pol == 2) {
      for (int i = 0; i < k; i++)
        s = min(s, abs(m.rr[o] - m.rr[gh[i]]) + abs(m.cc[o] - m.cc[gh[i]]));
    } else if (pol == 3) {
      for (int i = 0; i < k; i++) s = min(s, (int)m.d(o, gh[i]));
    } else {  // P4
      for (int i = 0; i < k; i++) {
        // some single-ghost reply captures iff o == g_i (swap: ghost i moves to p,
        // legal since o adjacent to p) or o adjacent to g_i (ghost moves onto o).
        if (m.d(o, gh[i]) <= 1) { s = INT_MIN; break; }
        s = min(s, (int)P.M[(size_t)o * m.n + gh[i]]);
      }
    }
    sc[j] = s;
    best = max(best, s);
  }
  int c = 0;
  for (int j = 0; j < nopt; j++) if (sc[j] == best) opt[c++] = m.cn[p][j];
  for (int j = 0; j < c; j++) pr[j] = 1.f / c;
  return c;
}

// P4 literal (brute-force over joint replies) for validation of the shortcut.
static int policy4_literal(const Map& m, int p, const int* gh, int k, int* opt) {
  int nopt = m.cdeg[p];
  long sc[5];
  long best = LONG_MIN;
  for (int j = 0; j < nopt; j++) {
    int o = m.cn[p][j];
    long worst = LONG_MAX;
    int tot = 1;
    for (int i = 0; i < k; i++) tot *= m.deg[gh[i]];
    for (int c = 0; c < tot; c++) {
      int x = c;
      long s = LONG_MAX;
      bool cap = false;
      for (int i = 0; i < k; i++) {
        int a = m.nb[gh[i]][x % m.deg[gh[i]]];
        x /= m.deg[gh[i]];
        if (a == o || (a == p && gh[i] == o)) cap = true;
        s = min(s, (long)m.d(o, a));
      }
      if (cap) s = LONG_MIN;
      worst = min(worst, s);
    }
    sc[j] = worst;
    best = max(best, worst);
  }
  int c = 0;
  for (int j = 0; j < nopt; j++) if (sc[j] == best) opt[c++] = m.cn[p][j];
  return c;
}

static inline bool cap1(int p, int g, int pp, int a) { return a == pp || (a == p && g == pp); }
static inline bool cap2(int p, int g1, int g2, int pp, int a, int b) {
  return a == pp || b == pp || (a == p && g1 == pp) || (b == p && g2 == pp);
}

// ---------------- R-game, k = 1 ----------------
static vector<uint16_t> game1(const Map& m, char order) {
  int n = m.n;
  vector<uint16_t> T((size_t)n * n, 0);
  for (int level = 1;; level++) {
    long added = 0;
    auto valid = [&](int pp, int a) { uint16_t v = T[(size_t)pp * n + a]; return v > 0 && v < level; };
#pragma omp parallel for schedule(dynamic, 4) reduction(+ : added)
    for (int p = 0; p < n; p++)
      for (int g = 0; g < n; g++) {
        if (p == g || T[(size_t)p * n + g]) continue;
        bool win;
        if (order == 'a') {
          win = false;
          for (int ia = 0; ia < m.deg[g] && !win; ia++) {
            int a = m.nb[g][ia];
            bool ok = true;
            for (int j = 0; j < m.cdeg[p] && ok; j++) {
              int pp = m.cn[p][j];
              if (cap1(p, g, pp, a)) continue;
              if (!valid(pp, a)) ok = false;
            }
            win = ok;
          }
        } else {
          win = true;
          for (int j = 0; j < m.cdeg[p] && win; j++) {
            int pp = m.cn[p][j];
            bool f = false;
            for (int ia = 0; ia < m.deg[g] && !f; ia++) {
              int a = m.nb[g][ia];
              if (cap1(p, g, pp, a) || valid(pp, a)) f = true;
            }
            win = f;
          }
        }
        if (win) { __atomic_store_n(&T[(size_t)p * n + g], (uint16_t)level, __ATOMIC_RELAXED); added++; }
      }
    if (!added) break;
  }
  return T;
}

// ---------------- R-game, k = 2 (retrograde with candidate sets) ----------------
static vector<uint16_t> game2(const Map& m, char order, int& maxlevel) {
  const int n = m.n;
  const size_t N3 = (size_t)n * n * n;
  vector<uint16_t> T(N3, 0);
  vector<uint8_t> cand(N3, 0);
  auto I = [n](int p, int a, int b) { return ((size_t)p * n + a) * n + b; };
  int nth = omp_get_max_threads();
  vector<vector<uint32_t>> loc(nth);
  vector<uint32_t> newl;
  maxlevel = 0;
  for (int level = 1;; level++) {
    double t0 = now();
    if (level > 1) {
      // mark canonical predecessors of states added at level-1
#pragma omp parallel for schedule(dynamic, 1024)
      for (size_t q = 0; q < newl.size(); q++) {
        size_t s = newl[q];
        int b = s % n, a = (s / n) % n, pp = s / ((size_t)n * n);
        for (int j = 0; j < m.cdeg[pp]; j++) {
          int p = m.cn[pp][j];
          for (int i1 = 0; i1 < m.deg[a]; i1++) {
            int g1 = m.nb[a][i1];
            if (g1 == p) continue;
            for (int i2 = 0; i2 < m.deg[b]; i2++) {
              int g2 = m.nb[b][i2];
              if (g2 == p) continue;
              size_t c = I(p, min(g1, g2), max(g1, g2));
              if (__atomic_load_n(&T[c], __ATOMIC_RELAXED) == 0)
                __atomic_store_n(&cand[c], (uint8_t)1, __ATOMIC_RELAXED);
            }
          }
        }
      }
    }
    for (auto& v : loc) v.clear();
    auto valid = [&](size_t i) {
      uint16_t v = __atomic_load_n(&T[i], __ATOMIC_RELAXED);
      return v > 0 && v < level;
    };
#pragma omp parallel for schedule(dynamic, 1)
    for (int p = 0; p < n; p++) {
      auto& out = loc[omp_get_thread_num()];
      for (int g2 = 0; g2 < n; g2++)
        for (int g1 = 0; g1 <= g2; g1++) {
          if (p == g1 || p == g2) continue;
          size_t i = I(p, g1, g2);
          if (level > 1) {
            if (!cand[i]) continue;
            cand[i] = 0;
          }
          if (T[i]) continue;
          bool win;
          if (order == 'a') {
            win = false;
            for (int i1 = 0; i1 < m.deg[g1] && !win; i1++) {
              int a = m.nb[g1][i1];
              for (int i2 = 0; i2 < m.deg[g2] && !win; i2++) {
                int b = m.nb[g2][i2];
                bool ok = true;
                for (int j = 0; j < m.cdeg[p] && ok; j++) {
                  int pp = m.cn[p][j];
                  if (cap2(p, g1, g2, pp, a, b)) continue;
                  if (!valid(I(pp, a, b))) ok = false;
                }
                win = ok;
              }
            }
          } else {
            win = true;
            for (int j = 0; j < m.cdeg[p] && win; j++) {
              int pp = m.cn[p][j];
              bool f = false;
              for (int i1 = 0; i1 < m.deg[g1] && !f; i1++) {
                int a = m.nb[g1][i1];
                for (int i2 = 0; i2 < m.deg[g2] && !f; i2++) {
                  int b = m.nb[g2][i2];
                  if (cap2(p, g1, g2, pp, a, b) || valid(I(pp, a, b))) f = true;
                }
              }
              win = f;
            }
          }
          if (win) {
            __atomic_store_n(&T[i], (uint16_t)level, __ATOMIC_RELAXED);
            __atomic_store_n(&T[I(p, g2, g1)], (uint16_t)level, __ATOMIC_RELAXED);
            out.push_back((uint32_t)i);
          }
        }
    }
    newl.clear();
    for (auto& v : loc) newl.insert(newl.end(), v.begin(), v.end());
    if (newl.empty()) break;
    maxlevel = level;
    if (level % 10 == 0 || level <= 2)
      fprintf(stderr, "  game2 %c level %d added %zu (%.2fs)\n", order, level, newl.size(), now() - t0);
  }
  return T;
}

// ---------------- summaries ----------------
struct GameSum {
  long states = 0, forced = 0, forced500 = 0, maxT = 0; double sumT = 0;
  long pstates = 0, pforced = 0, pmaxT = 0; double psumT = 0;  // protocol-valid starts
};
static void addT(GameSum& s, long t, bool prot) {
  s.states++;
  if (t) { s.forced++; s.sumT += t; s.maxT = max(s.maxT, t); if (t <= 500) s.forced500++; }
  if (prot) {
    s.pstates++;
    if (t) { s.pforced++; s.psumT += t; s.pmaxT = max(s.pmaxT, t); }
  }
}
static void print_game(const string& name, int k, char order, const GameSum& s, int Tdef,
                       const vector<int>& sampT) {
  long sf = 0; double ss = 0; long sm = 0;
  for (int t : sampT) if (t) { sf++; ss += t; sm = max<long>(sm, t); }
  printf("GAME map=%s k=%d order=%c states=%ld forced=%ld frac=%.6f forced_le500=%ld maxT=%ld meanT=%.3f "
         "prot_states=%ld prot_forced=%ld prot_frac=%.6f prot_maxT=%ld prot_meanT=%.3f default_T=%d "
         "samp500_forced=%ld samp500_meanT=%.3f samp500_maxT=%ld\n",
         name.c_str(), k, order, s.states, s.forced, s.forced / (double)s.states, s.forced500, s.maxT,
         s.forced ? s.sumT / s.forced : 0.0, s.pstates, s.pforced, s.pstates ? s.pforced / (double)s.pstates : 0.0,
         s.pmaxT, s.pforced ? s.psumT / s.pforced : 0.0, Tdef, sf, sf ? ss / sf : 0.0, sm);
  fflush(stdout);
}

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage\n"); return 1; }
  string path = argv[1], name = argv[2];
  bool vend = atoi(argv[3]);
  string tasks = argv[4];
  vector<int> H2 = {200};
  if (argc > 5 && string(argv[5]) != "-") {
    H2.clear();
    stringstream ss(argv[5]); string x;
    while (getline(ss, x, ',')) H2.push_back(stoi(x));
  }
  string dump = argc > 6 ? argv[6] : "";
  vector<int> pols = {1, 3, 4};
  if (getenv("POLICIES")) {
    pols.clear();
    stringstream ss(getenv("POLICIES")); string x;
    while (getline(ss, x, ',')) pols.push_back(stoi(x));
  }
  if (getenv("MIND")) MIND = atoi(getenv("MIND"));
  Map m = load_map(path, vend);
  const int n = m.n;
  printf("MAP name=%s n=%d R=%d C=%d pstart=(%d,%d) ghosts=", name.c_str(), n, m.R, m.C,
         m.rr[m.pstart], m.cc[m.pstart]);
  for (int x : m.gstarts) printf("(%d,%d)", m.rr[x], m.cc[x]);
  printf(" threads=%d\n", omp_get_max_threads());
  auto has = [&](const string& t) { return ("," + tasks + ",").find("," + t + ",") != string::npos; };
  const int NS = 500;
  vector<vector<int>> samp1(NS), samp2(NS);
  for (int i = 0; i < NS; i++) { samp1[i] = sample_start(m, 1, i); samp2[i] = sample_start(m, 2, i); }
  {  // print a fingerprint of the sampled starts
    long h1 = 0, h2 = 0;
    for (int i = 0; i < NS; i++) {
      for (int x : samp1[i]) h1 = h1 * 1000003 % 998244353 + x;
      for (int x : samp2[i]) h2 = h2 * 1000003 % 998244353 + x;
    }
    printf("SAMPLES map=%s seed0_k1=(%d,%d)->(%d,%d) seed0_k2=(%d,%d)->(%d,%d),(%d,%d) fp1=%ld fp2=%ld\n",
           name.c_str(), m.rr[samp1[0][0]], m.cc[samp1[0][0]], m.rr[samp1[0][1]], m.cc[samp1[0][1]],
           m.rr[samp2[0][0]], m.cc[samp2[0][0]], m.rr[samp2[0][1]], m.cc[samp2[0][1]], m.rr[samp2[0][2]],
           m.cc[samp2[0][2]], h1, h2);
  }
  PolCtx P;
  P.m = &m;
  P.M.assign((size_t)n * n, 0);
  for (int o = 0; o < n; o++)
    for (int g = 0; g < n; g++) {
      int b = INT_MAX;
      for (int i = 0; i < m.deg[g]; i++) b = min(b, (int)m.d(o, m.nb[g][i]));
      P.M[(size_t)o * n + g] = b;
    }
  if (has("checkp4")) {  // validate P4 shortcut against literal enumeration
    long bad = 0, tot = 0;
    for (int p = 0; p < n; p++)
      for (int g1 = 0; g1 < n; g1++)
        for (int g2 = 0; g2 < n; g2 += (n > 60 ? 7 : 1)) {
          if (p == g1 || p == g2) continue;
          int gh[2] = {g1, g2}, o1[5], o2[5]; float pr[5];
          for (int k = 1; k <= 2; k++) {
            int c1 = policy_dist(P, 4, p, gh, k, o1, pr), c2 = policy4_literal(m, p, gh, k, o2);
            tot++;
            if (c1 != c2 || !equal(o1, o1 + c1, o2)) bad++;
          }
        }
    printf("CHECKP4 map=%s tested=%ld mismatches=%ld\n", name.c_str(), tot, bad);
  }

  // ---------- games ----------
  vector<uint16_t> T2last;
  for (int k = 1; k <= 2; k++) {
    if (!has(k == 1 ? "g1" : "g2")) continue;
    for (char order : {'a', 'b'}) {
      double t0 = now();
      GameSum s;
      int Tdef; vector<int> sampT;
      int maxlevel = 0;
      if (k == 1) {
        auto T = game1(m, order);
        for (int p = 0; p < n; p++)
          for (int g = 0; g < n; g++)
            if (p != g) addT(s, T[(size_t)p * n + g], m.d(p, g) >= MIND);
        Tdef = T[(size_t)m.pstart * n + m.gstarts[0]];
        for (auto& x : samp1) sampT.push_back(T[(size_t)x[0] * n + x[1]]);
        if (!dump.empty()) {
          FILE* f = fopen((dump + "_game1" + order + ".txt").c_str(), "w");
          for (int p = 0; p < n; p++) for (int g = 0; g < n; g++) if (p != g) fprintf(f, "%d %d %d\n", p, g, T[(size_t)p * n + g]);
          fclose(f);
        }
      } else {
        auto T = game2(m, order, maxlevel);
        T2last = T;
        for (int p = 0; p < n; p++)
          for (int g1 = 0; g1 < n; g1++)
            for (int g2 = 0; g2 < n; g2++)
              if (p != g1 && p != g2)
                addT(s, T[((size_t)p * n + g1) * n + g2], m.d(p, g1) >= MIND && m.d(p, g2) >= MIND);
        {  // same statistics restricted to states with all three cells distinct (g1 != g2)
          long st = 0, fo = 0, mx = 0, pst = 0, pfo = 0; double sum = 0;
          for (int p = 0; p < n; p++)
            for (int g1 = 0; g1 < n; g1++)
              for (int g2 = 0; g2 < n; g2++) {
                if (p == g1 || p == g2 || g1 == g2) continue;
                long t = T[((size_t)p * n + g1) * n + g2];
                bool pr = m.d(p, g1) >= MIND && m.d(p, g2) >= MIND;
                st++; pst += pr;
                if (t) { fo++; sum += t; mx = max(mx, t); pfo += pr; }
              }
          printf("GAMED map=%s k=2 order=%c distinct_states=%ld forced=%ld frac=%.6f maxT=%ld meanT=%.3f prot_states=%ld prot_forced=%ld prot_frac=%.6f\n",
                 name.c_str(), order, st, fo, fo / (double)st, mx, fo ? sum / fo : 0.0, pst, pfo, pst ? pfo / (double)pst : 0.0);
        }
        Tdef = T[((size_t)m.pstart * n + m.gstarts[0]) * n + m.gstarts[1]];
        for (auto& x : samp2) sampT.push_back(T[((size_t)x[0] * n + x[1]) * n + x[2]]);
        if (!dump.empty()) {
          FILE* f = fopen((dump + "_game2" + order + ".txt").c_str(), "w");
          for (int p = 0; p < n; p++) for (int g1 = 0; g1 < n; g1++) for (int g2 = 0; g2 < n; g2++)
            if (p != g1 && p != g2) fprintf(f, "%d %d %d %d\n", p, g1, g2, T[((size_t)p * n + g1) * n + g2]);
          fclose(f);
        }
      }
      print_game(name, k, order, s, Tdef, sampT);
      {  // CDF of forced capture time over protocol-valid starts (for cross-checks with R-opt(P1))
        vector<long> hist(70000, 0);
        long pc = 0;
        if (k == 1) {
          auto T = game1(m, order);
          for (int p = 0; p < n; p++) for (int g = 0; g < n; g++) if (m.d(p, g) >= MIND) { pc++; hist[T[(size_t)p * n + g]]++; }
        } else {
          for (long t = 0; t < 70000; t++) hist[t] = 0;
          for (int p = 0; p < n; p++) for (int g1 = 0; g1 < n; g1++) {
            if (m.d(p, g1) < MIND) continue;
            for (int g2 = 0; g2 < n; g2++) if (m.d(p, g2) >= MIND) { pc++; hist[T2last[((size_t)p * n + g1) * n + g2]]++; }
          }
        }
        printf("GAMECDF map=%s k=%d order=%c", name.c_str(), k, order);
        long cum = 0; size_t hi = 0;
        for (int h : CURVE) {
          while ((int)hi < h) { hi++; cum += hist[hi]; }
          printf(" le%d=%.6f", h, cum / (double)pc);
        }
        printf("\n");
      }
      T2last.clear(); T2last.shrink_to_fit();
      fprintf(stderr, "game k=%d order=%c done in %.1fs\n", k, order, now() - t0);
    }
  }

  // =====================================================================
  // R-opt MDPs.  We iterate the SURVIVAL probability
  //   E_t(s) = min_{joint ghost move g'} (1/c) * sum_{p' in supp pi(.|s)} [no capture] * E_{t-1}(p', g')
  //   E_0 = 1 on non-captured states, E = 0 stored on captured cells (p in ghosts).
  // V_t = P(capture within t) = 1 - E_t.  (Equivalent to max-capture DP since every
  // policy here is uniform over its option set; survival form keeps full relative
  // precision when V is close to 1.)  Values in double.
  // =====================================================================
  auto report_line = [&](const char* tag, int k, int pol, int H, double Edef, double Esamp, double Eprot,
                         double Eprotmax, long nzero, long pc, double maxdiff, int conv) {
    printf("%s map=%s k=%d pol=P%d H=%d V_default=%.9f V_samp500_mean=%.9f V_protocol_exact_mean=%.9f "
           "V_protocol_min=%.9f surv_default=%.4e surv_samp500_mean=%.4e surv_protocol_mean=%.4e "
           "protocol_frac_sure_capture=%.6f last_step_maxdiff=%.3g fixpoint_at=%d\n",
           tag, name.c_str(), k, pol, H, 1 - Edef, 1 - Esamp, 1 - Eprot, 1 - Eprotmax, Edef, Esamp, Eprot,
           nzero / (double)pc, maxdiff, conv);
  };
  if (has("m1")) {
    vector<int> Hs = {200, 500};
    if (!dump.empty()) Hs = {1, 2, 3, 5, 8, 13, 20};
    for (int pol : pols) {
      double t0 = now();
      vector<double> V((size_t)n * n), W((size_t)n * n, 0.0);
      for (int p = 0; p < n; p++) for (int g = 0; g < n; g++) V[(size_t)p * n + g] = (p == g) ? 0.0 : 1.0;
      int Hmax = *max_element(Hs.begin(), Hs.end());
      int conv = -1;
      for (int t = 1; t <= Hmax; t++) {
        double maxdiff = 0;
#pragma omp parallel for schedule(dynamic, 4) reduction(max : maxdiff)
        for (int p = 0; p < n; p++) {
          int opt[5]; float pr[5];
          for (int g = 0; g < n; g++) {
            size_t wi = (size_t)p * n + g;
            if (p == g) { W[wi] = 0; continue; }
            int c = policy_dist(P, pol, p, &g, 1, opt, pr);
            double best = 2;
            for (int ia = 0; ia < m.deg[g]; ia++) {
              int a = m.nb[g][ia];
              double q = 0;
              for (int j = 0; j < c; j++)
                if (!cap1(p, g, opt[j], a)) q += V[(size_t)opt[j] * n + a];
              best = min(best, q / c);
            }
            W[wi] = best;
            maxdiff = max(maxdiff, fabs(best - V[wi]));
          }
        }
        swap(V, W);
        if (maxdiff == 0 && conv < 0) conv = t;
        bool mainH = find(Hs.begin(), Hs.end(), t) != Hs.end();
        bool curveH = find(CURVE.begin(), CURVE.end(), t) != CURVE.end();
        if (mainH || curveH) {
          double sm = 0, pm = 0, pmax = 0; long pc = 0, nz = 0;
          for (auto& x : samp1) sm += V[(size_t)x[0] * n + x[1]];
          for (int p = 0; p < n; p++) for (int g = 0; g < n; g++)
            if (m.d(p, g) >= MIND) { double e = V[(size_t)p * n + g]; pm += e; pc++; pmax = max(pmax, e); nz += (e == 0); }
          report_line(mainH ? "MDP" : "CURVE", 1, pol, t, V[(size_t)m.pstart * n + m.gstarts[0]], sm / NS, pm / pc,
                      pmax, nz, pc, maxdiff, conv);
          fflush(stdout);
        }
        if (mainH && !dump.empty()) {
          FILE* f = fopen((dump + "_mdp1_P" + to_string(pol) + "_H" + to_string(t) + ".txt").c_str(), "w");
          for (int p = 0; p < n; p++) for (int g = 0; g < n; g++) if (p != g) fprintf(f, "%d %d %.12f\n", p, g, 1 - V[(size_t)p * n + g]);
          fclose(f);
        }
      }
      fprintf(stderr, "mdp k=1 P%d done in %.1fs\n", pol, now() - t0);
    }
  }

  // ---------- MDP k=2 (ghost-swap-symmetric triangular storage) ----------
  if (has("m2")) {
    vector<int> Hs = H2;
    if (!dump.empty()) Hs = {1, 2, 3, 5, 8, 13, 20};
    const size_t TT = (size_t)n * (n + 1) / 2;
    auto tri = [](int a, int b) -> size_t {
      return a <= b ? (size_t)b * (b + 1) / 2 + a : (size_t)a * (a + 1) / 2 + b;
    };
    for (int pol : pols) {
      double t0 = now();
      vector<REAL> V(n * TT), W(n * TT, 0);
      for (int p = 0; p < n; p++)
        for (int g2 = 0; g2 < n; g2++)
          for (int g1 = 0; g1 <= g2; g1++) V[p * TT + tri(g1, g2)] = (p == g1 || p == g2) ? 0 : 1;
      int Hmax = *max_element(Hs.begin(), Hs.end());
      int conv = -1;
      int nth = omp_get_max_threads();
      const bool fast = (pol == 1) && !getenv("NOFAST");  // NOFAST=1 forces the generic path (cross-check)
      vector<vector<REAL>> Sbuf(fast ? nth : 0, vector<REAL>(TT));
      for (int t = 1; t <= Hmax; t++) {
        double maxdiff = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(max : maxdiff)
        for (int p = 0; p < n; p++) {
          int opt[5]; float pr[5];
          const REAL* Vp[5];
          REAL* S = nullptr;
          int cp = m.cdeg[p];
          if (fast) {
            // P1 fast path: S(a,b) = sum_{p' in CN[p]} E(p',a,b); non-swap captures are the
            // stored zeros; joint moves where a ghost enters p (swap possible) are summed directly.
            S = Sbuf[omp_get_thread_num()].data();
            const REAL* s0 = &V[m.cn[p][0] * TT];
            for (size_t x = 0; x < TT; x++) S[x] = s0[x];
            for (int j = 1; j < cp; j++) {
              const REAL* sj = &V[m.cn[p][j] * TT];
              for (size_t x = 0; x < TT; x++) S[x] += sj[x];
            }
          }
          for (int g2 = 0; g2 < n; g2++)
            for (int g1 = 0; g1 <= g2; g1++) {
              size_t wi = p * TT + tri(g1, g2);
              if (p == g1 || p == g2) { W[wi] = 0; continue; }
              REAL best = 1e30;  // q below is an unnormalised sum (up to c), so start above any c
              if (fast) {
                for (int i1 = 0; i1 < m.deg[g1]; i1++) {
                  int a = m.nb[g1][i1];
                  for (int i2 = 0; i2 < m.deg[g2]; i2++) {
                    int b = m.nb[g2][i2];
                    REAL q;
                    if (a != p && b != p) q = S[tri(a, b)];  // no swap capture possible
                    else {  // a ghost moves onto p: sum directly (no subtraction => no cancellation)
                      q = 0;
                      size_t ti = tri(a, b);
                      for (int j = 0; j < cp; j++)
                        if (!cap2(p, g1, g2, m.cn[p][j], a, b)) q += V[m.cn[p][j] * TT + ti];
                    }
                    best = min(best, q);
                  }
                }
                best /= cp;
              } else {
                int gh[2] = {g1, g2};
                int c = policy_dist(P, pol, p, gh, 2, opt, pr);
                for (int j = 0; j < c; j++) Vp[j] = &V[opt[j] * TT];
                for (int i1 = 0; i1 < m.deg[g1]; i1++) {
                  int a = m.nb[g1][i1];
                  for (int i2 = 0; i2 < m.deg[g2]; i2++) {
                    int b = m.nb[g2][i2];
                    size_t ti = tri(a, b);
                    REAL q = 0;
                    for (int j = 0; j < c; j++)
                      if (!cap2(p, g1, g2, opt[j], a, b)) q += Vp[j][ti];
                    best = min(best, q);
                  }
                }
                best /= c;
              }
              W[wi] = best;
              maxdiff = max(maxdiff, (double)fabs((double)best - (double)V[wi]));
            }
        }
        swap(V, W);
        if (maxdiff == 0 && conv < 0) conv = t;
        if (t % 50 == 0) fprintf(stderr, "  mdp2 P%d t=%d maxdiff=%.3g (%.1fs)\n", pol, t, maxdiff, now() - t0);
        // Exact fixpoint: E_t == E_{t-1} bit-for-bit implies E_{t'} == E_t for all t' > t
        // (deterministic operator), so later horizons are reported from E_t.
        bool fix = (maxdiff == 0) && dump.empty();
        vector<int> todo;
        for (int h : Hs) if (h == t || (fix && h > t)) todo.push_back(h);
        for (int h : CURVE) if (h <= Hmax && (h == t || (fix && h > t)) && find(todo.begin(), todo.end(), h) == todo.end()) todo.push_back(-h);
        if (!todo.empty()) {
          double sm = 0, pm = 0, pmax = 0; long pc = 0, nz = 0;
          for (auto& x : samp2) sm += V[x[0] * TT + tri(x[1], x[2])];
#pragma omp parallel for reduction(+ : pm, pc, nz) reduction(max : pmax)
          for (int p = 0; p < n; p++)
            for (int g1 = 0; g1 < n; g1++) {
              if (m.d(p, g1) < MIND) continue;
              for (int g2 = 0; g2 < n; g2++)
                if (m.d(p, g2) >= MIND) { double e = V[p * TT + tri(g1, g2)]; pm += e; pc++; pmax = max(pmax, e); nz += (e == 0); }
            }
          for (int h : todo)
            report_line(h > 0 ? "MDP" : "CURVE", 2, pol, abs(h), V[m.pstart * TT + tri(m.gstarts[0], m.gstarts[1])],
                        sm / NS, pm / pc, pmax, nz, pc, maxdiff, conv);
          fflush(stdout);
        }
        if (fix) { fprintf(stderr, "  exact fixpoint at t=%d; stopping\n", t); break; }
        if (find(Hs.begin(), Hs.end(), t) != Hs.end() && !dump.empty()) {
          FILE* f = fopen((dump + "_mdp2_P" + to_string(pol) + "_H" + to_string(t) + ".txt").c_str(), "w");
          for (int p = 0; p < n; p++) for (int g1 = 0; g1 < n; g1++) for (int g2 = 0; g2 < n; g2++)
            if (p != g1 && p != g2) fprintf(f, "%d %d %d %.12f\n", p, g1, g2, 1 - (double)V[p * TT + tri(g1, g2)]);
          fclose(f);
        }
      }
      fprintf(stderr, "mdp k=2 P%d done in %.1fs\n", pol, now() - t0);
    }
  }
  return 0;
}
