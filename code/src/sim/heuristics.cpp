#include "heuristics.hpp"

#include <array>
#include <charconv>
#include <climits>
#include <cstdio>
#include <stdexcept>

namespace pm {

namespace {

// Legal ghost moves in the research order UP, DOWN, LEFT, RIGHT.
struct Moves {
    int n = 0;
    int dir[4];
    int cell[4];
};

inline Moves moves_of(const Maze& m, int cell) {
    Moves mv;
    for (int d = 0; d < 4; d++) {
        const int c = m.neighbor(cell, d);
        if (c >= 0) {
            mv.dir[mv.n] = d;
            mv.cell[mv.n] = c;
            mv.n++;
        }
    }
    return mv;
}

inline void vmin(uint16_t* out, const uint16_t* a, const uint16_t* b, int n) {
    for (int i = 0; i < n; i++)
        out[i] = a[i] < b[i] ? a[i] : b[i];
}

inline int count_lt(const uint16_t* dp, const uint16_t* mm, int n) {
    int cnt = 0;
    for (int i = 0; i < n; i++)
        cnt += dp[i] < mm[i];
    return cnt;
}

inline int metric(const Maze& m, int a, int b, bool manhattan) {
    return manhattan ? m.manhattan(a, b) : m.dist(a, b);
}

// ---------------------------------------------------------------- research ports (sampling)

// greedy step toward target t (research greedy_step); returns a Dir.
int greedy_step(const Maze& m, int g, int t, bool manhattan, Stream& rng) {
    const Moves mv = moves_of(m, g);
    int best = INT_MAX, cnt = 0, ch = mv.dir[0];
    for (int i = 0; i < mv.n; i++) {
        const int sc = metric(m, mv.cell[i], t, manhattan);
        if (sc < best) {
            best = sc;
            cnt = 1;
            ch = mv.dir[i];
        } else if (sc == best) {
            cnt++;
            if (rng.uniform(cnt) == 0) ch = mv.dir[i];
        }
    }
    return ch;
}

struct G3Ctx {
    const Maze* M;
    int p, k;
    const int* g;
    Stream* rng;
    std::vector<uint16_t> buf;
    int cur[4];
    int bestS, bestSum, cnt;
    int best[4];
};

void g3_rec(G3Ctx& X, int j, const uint16_t* prev, int sumd) {
    const Maze& M = *X.M;
    const int n = M.n();
    const Moves mv = moves_of(M, X.g[j]);
    for (int i = 0; i < mv.n; i++) {
        const int gm = mv.cell[i];
        X.cur[j] = mv.dir[i];
        const uint16_t* mm;
        if (j == 0) {
            mm = M.dist_row(gm);
        } else {
            vmin(&X.buf[static_cast<size_t>(j) * n], prev, M.dist_row(gm), n);
            mm = &X.buf[static_cast<size_t>(j) * n];
        }
        const int sd = sumd + M.dist(gm, X.p);
        if (j + 1 < X.k && j + 1 < kMaxGhosts) {
            g3_rec(X, j + 1, mm, sd);
            continue;
        }
        const int s = count_lt(M.dist_row(X.p), mm, n);
        if (s < X.bestS || (s == X.bestS && sd < X.bestSum)) {
            X.bestS = s;
            X.bestSum = sd;
            X.cnt = 1;
            for (int q = 0; q < X.k; q++)
                X.best[q] = X.cur[q];
        } else if (s == X.bestS && sd == X.bestSum) {
            X.cnt++;
            if (X.rng->uniform(X.cnt) == 0)
                for (int q = 0; q < X.k; q++)
                    X.best[q] = X.cur[q];
        }
    }
}

void g3_search(const Maze& M, const State& s, Stream& rng, G3Ctx& X) {
    X.M = &M;
    X.p = s.pac;
    X.k = s.k;
    X.g = s.ghost.data();
    X.rng = &rng;
    X.buf.assign(static_cast<size_t>(s.k) * M.n(), 0);
    X.bestS = INT_MAX;
    X.bestSum = INT_MAX;
    X.cnt = 0;
    g3_rec(X, 0, nullptr, 0);
}

// Research g4_target; returns a cell.
int g4_target(const Maze& M, int p, const int* g, int k, int j, Stream& rng) {
    if (k == 1 || j == 0) return p;
    int o = -1, od = INT_MAX;
    for (int i = 0; i < k; i++)
        if (i != j) {
            const int dd = M.dist(g[j], g[i]);
            if (dd < od) {
                od = dd;
                o = i;
            }
        }
    const int dpg = M.dist(p, g[j]);
    const int mm = j < dpg ? j : dpg;
    const uint16_t* dp = M.dist_row(p);
    const uint16_t* dO = M.dist_row(g[o]);
    const uint16_t* dG = M.dist_row(g[j]);
    int bestA = -1, bestB = INT_MAX, cnt = 0, t = p;
    for (int c = 0; c < M.n(); c++)
        if (dp[c] == mm) {
            const int a = dO[c], b = dG[c];
            if (a > bestA || (a == bestA && b < bestB)) {
                bestA = a;
                bestB = b;
                cnt = 1;
                t = c;
            } else if (a == bestA && b == bestB) {
                cnt++;
                if (rng.uniform(cnt) == 0) t = c;
            }
        }
    if (t == g[j]) t = p;
    return t;
}

struct OthCtx {
    const Maze* M;
    int p, k;
    const int* g;
    int xcell[4];
    int xdir[4];
    int idx[4];
    int nidx;
    Stream* rng;
    int bestS, bestSum, cnt;
    int best[4];
};

void oth_rec(OthCtx& X, int q, int sumd) {
    const Maze& M = *X.M;
    if (q == X.nidx) {
        const int s = voronoi_count(M, X.p, X.xcell, X.k);
        if (s < X.bestS || (s == X.bestS && sumd < X.bestSum)) {
            X.bestS = s;
            X.bestSum = sumd;
            X.cnt = 1;
            for (int j = 0; j < X.k; j++)
                X.best[j] = X.xdir[j];
        } else if (s == X.bestS && sumd == X.bestSum) {
            X.cnt++;
            if (X.rng->uniform(X.cnt) == 0)
                for (int j = 0; j < X.k; j++)
                    X.best[j] = X.xdir[j];
        }
        return;
    }
    const int j = X.idx[q];
    const Moves mv = moves_of(M, X.g[j]);
    for (int i = 0; i < mv.n; i++) {
        X.xcell[j] = mv.cell[i];
        X.xdir[j] = mv.dir[i];
        oth_rec(X, q + 1, sumd + M.dist(mv.cell[i], X.p));
    }
}

int nearest_ghost(const Maze& M, const State& s) {
    int is = 0;
    for (int j = 1; j < s.k; j++)
        if (M.dist(s.ghost[j], s.pac) < M.dist(s.ghost[is], s.pac)) is = j;
    return is;
}

void g5_act(const Maze& M, const State& s, Stream& rng, int* out) {
    G3Ctx X;
    g3_search(M, s, rng, X);
    const int Scur = voronoi_count(M, s.pac, s.ghost.data(), s.k);
    if (X.bestS < Scur) {
        for (int j = 0; j < s.k; j++)
            out[j] = X.best[j];
        return;
    }
    const int is = nearest_ghost(M, s);
    OthCtx Y;
    Y.M = &M;
    Y.p = s.pac;
    Y.k = s.k;
    Y.g = s.ghost.data();
    Y.rng = &rng;
    Y.xdir[is] = greedy_step(M, s.ghost[is], s.pac, false, rng);
    Y.xcell[is] = M.neighbor(s.ghost[is], Y.xdir[is]);
    Y.nidx = 0;
    for (int j = 0; j < s.k; j++)
        if (j != is) Y.idx[Y.nidx++] = j;
    Y.bestS = INT_MAX;
    Y.bestSum = INT_MAX;
    Y.cnt = 0;
    oth_rec(Y, 0, 0);
    for (int j = 0; j < s.k; j++)
        out[j] = Y.best[j];
}

// ---------------------------------------------------------------- exact distributions

using Dense = std::array<double, 256>;

uint16_t joint_of(const int* dirs, int k) {
    uint16_t a = 0;
    for (int j = 0; j < k; j++)
        a = uint16_t(a | (dirs[j] << (2 * j)));
    return a;
}

std::vector<JointProb> compress(const Dense& P, int k) {
    std::vector<JointProb> out;
    const int N = 1 << (2 * k);
    for (int a = 0; a < N; a++)
        if (P[a] > 0) out.push_back({uint16_t(a), P[a]});
    return out;
}

// Product of per-ghost marginals marg[j][dir].
Dense product(const std::array<std::array<double, 4>, 4>& marg, int k) {
    Dense P{};
    const int N = 1 << (2 * k);
    for (int a = 0; a < N; a++) {
        double p = 1.0;
        for (int j = 0; j < k && p > 0; j++)
            p *= marg[j][(a >> (2 * j)) & 3];
        P[a] = p;
    }
    return P;
}

// Argmin set of the per-ghost greedy step toward t, as a Dir mask.
uint8_t argmin_dirs(const Maze& m, int g, int t, bool manhattan) {
    const Moves mv = moves_of(m, g);
    int best = INT_MAX;
    uint8_t mask = 0;
    for (int i = 0; i < mv.n; i++) {
        const int sc = metric(m, mv.cell[i], t, manhattan);
        if (sc < best) {
            best = sc;
            mask = uint8_t(1u << mv.dir[i]);
        } else if (sc == best) {
            mask |= uint8_t(1u << mv.dir[i]);
        }
    }
    return mask;
}

void add_uniform_mask(std::array<double, 4>& marg, uint8_t mask, double w) {
    const int c = __builtin_popcount(mask);
    for (int d = 0; d < 4; d++)
        if (mask >> d & 1) marg[d] += w / c;
}

// Enumerates joint moves of the ghosts in `slots` (others fixed in xcell/xdir); returns the
// lexicographic minimisers of (|S|, sum over `slots` of dist to Pac-Man) as joint indices.
void argmin_joint(const Maze& M, const State& s, const int* slots, int nslots, int* xcell,
                  int* xdir, std::vector<uint16_t>& ties) {
    int bestS = INT_MAX, bestSum = INT_MAX;
    ties.clear();
    int idx[4] = {0, 0, 0, 0};
    Moves mv[4];
    for (int q = 0; q < nslots; q++)
        mv[q] = moves_of(M, s.ghost[slots[q]]);
    while (true) {
        int sumd = 0;
        for (int q = 0; q < nslots; q++) {
            const int j = slots[q];
            xcell[j] = mv[q].cell[idx[q]];
            xdir[j] = mv[q].dir[idx[q]];
            sumd += M.dist(xcell[j], s.pac);
        }
        const int S = voronoi_count(M, s.pac, xcell, s.k);
        if (S < bestS || (S == bestS && sumd < bestSum)) {
            bestS = S;
            bestSum = sumd;
            ties.clear();
        }
        if (S == bestS && sumd == bestSum) ties.push_back(joint_of(xdir, s.k));
        int q = 0;
        while (q < nslots) {
            if (++idx[q] < mv[q].n) break;
            idx[q] = 0;
            q++;
        }
        if (q == nslots) break;
    }
}

int g3_best_score(const Maze& M, const State& s, std::vector<uint16_t>& ties) {
    int slots[4] = {0, 1, 2, 3}, xcell[4], xdir[4];
    argmin_joint(M, s, slots, s.k, xcell, xdir, ties);
    // Recompute |S| of the first tie.
    for (int j = 0; j < s.k; j++) {
        xdir[j] = joint_action(ties[0], j);
        xcell[j] = M.neighbor(s.ghost[j], xdir[j]);
    }
    return voronoi_count(M, s.pac, xcell, s.k);
}

} // namespace

int voronoi_count(const Maze& m, int p, const int* x, int k) {
    const int n = m.n();
    const uint16_t* dp = m.dist_row(p);
    int cnt = 0;
    for (int c = 0; c < n; c++) {
        uint16_t mn = UINT16_MAX;
        for (int j = 0; j < k; j++) {
            const uint16_t d = m.dist(x[j], c);
            if (d < mn) mn = d;
        }
        cnt += dp[c] < mn;
    }
    return cnt;
}

void HeuristicTeam::act(const Maze& M, const State& s, Stream& rng, int* out) {
    const int k = s.k;
    if (k < 1 || k > kMaxGhosts) throw std::invalid_argument("HeuristicTeam: bad k");
    switch (rule_) {
    case GhostRule::G0:
        for (int j = 0; j < k; j++) {
            const Moves mv = moves_of(M, s.ghost[j]);
            out[j] = mv.dir[rng.uniform(mv.n)];
        }
        return;
    case GhostRule::G1:
        for (int j = 0; j < k; j++)
            out[j] = greedy_step(M, s.ghost[j], s.pac, true, rng);
        return;
    case GhostRule::G2:
        for (int j = 0; j < k; j++)
            out[j] = greedy_step(M, s.ghost[j], s.pac, false, rng);
        return;
    case GhostRule::G3: {
        G3Ctx X;
        g3_search(M, s, rng, X);
        for (int j = 0; j < k; j++)
            out[j] = X.best[j];
        return;
    }
    case GhostRule::G4: {
        // Targets are computed from the same observed state for all ghosts, then the steps.
        int tg[4];
        for (int j = 0; j < k; j++)
            tg[j] = g4_target(M, s.pac, s.ghost.data(), k, j, rng);
        for (int j = 0; j < k; j++)
            out[j] = greedy_step(M, s.ghost[j], tg[j], false, rng);
        return;
    }
    case GhostRule::G5:
        g5_act(M, s, rng, out);
        return;
    }
    throw std::logic_error("HeuristicTeam: bad rule");
}

std::string HeuristicTeam::name() const {
    return "G" + std::to_string(static_cast<int>(rule_));
}

EpsilonTeam::EpsilonTeam(std::shared_ptr<GhostTeamPolicy> base, double eps)
    : base_(std::move(base)), eps_(eps) {
    if (!base_) throw std::invalid_argument("EpsilonTeam: null base");
    if (!(eps >= 0.0 && eps <= 1.0)) throw std::invalid_argument("EpsilonTeam: eps not in [0,1]");
}

void EpsilonTeam::act(const Maze& m, const State& s, Stream& rng, int* out) {
    base_->act(m, s, rng, out);
    for (int j = 0; j < s.k; j++) {
        if (rng.uniform01() < eps_) {
            const Moves mv = moves_of(m, s.ghost[j]);
            out[j] = mv.dir[rng.uniform(mv.n)];
        }
    }
}

std::string EpsilonTeam::name() const {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%s:%g", base_->name().c_str(), eps_);
    return buf;
}

std::shared_ptr<GhostTeamPolicy> make_ghost_team(std::string_view spec) {
    const size_t colon = spec.find(':');
    const std::string_view rule = spec.substr(0, colon);
    if (rule.size() != 2 || rule[0] != 'G' || rule[1] < '0' || rule[1] > '5')
        throw std::invalid_argument("unknown ghost team: " + std::string(spec));
    auto base = std::make_shared<HeuristicTeam>(static_cast<GhostRule>(rule[1] - '0'));
    if (colon == std::string_view::npos) return base;
    const std::string eps_text(spec.substr(colon + 1));
    size_t used = 0;
    double eps = 0;
    try {
        eps = std::stod(eps_text, &used);
    } catch (const std::exception&) {
        used = 0;
    }
    if (used == 0 || used != eps_text.size())
        throw std::invalid_argument("bad epsilon in ghost team: " + std::string(spec));
    return std::make_shared<EpsilonTeam>(base, eps);
}

std::vector<JointProb> team_distribution(GhostRule rule, const Maze& M, const State& s) {
    const int k = s.k;
    if (k < 1 || k > kMaxGhosts) throw std::invalid_argument("team_distribution: bad k");
    std::array<std::array<double, 4>, 4> marg{};
    switch (rule) {
    case GhostRule::G0:
        for (int j = 0; j < k; j++)
            add_uniform_mask(marg[j], ghost_legal(M, s.ghost[j]), 1.0);
        return compress(product(marg, k), k);
    case GhostRule::G1:
    case GhostRule::G2:
        for (int j = 0; j < k; j++)
            add_uniform_mask(marg[j], argmin_dirs(M, s.ghost[j], s.pac, rule == GhostRule::G1),
                             1.0);
        return compress(product(marg, k), k);
    case GhostRule::G4:
        for (int j = 0; j < k; j++) {
            std::vector<int> targets;
            if (k == 1 || j == 0) {
                targets.push_back(s.pac);
            } else {
                int o = -1, od = INT_MAX;
                for (int i = 0; i < k; i++)
                    if (i != j && M.dist(s.ghost[j], s.ghost[i]) < od) {
                        od = M.dist(s.ghost[j], s.ghost[i]);
                        o = i;
                    }
                const int dpg = M.dist(s.pac, s.ghost[j]);
                const int mm = j < dpg ? j : dpg;
                int bestA = -1, bestB = INT_MAX;
                for (int c = 0; c < M.n(); c++) {
                    if (M.dist(s.pac, c) != mm) continue;
                    const int a = M.dist(s.ghost[o], c), b = M.dist(s.ghost[j], c);
                    if (a > bestA || (a == bestA && b < bestB)) {
                        bestA = a;
                        bestB = b;
                        targets.clear();
                    }
                    if (a == bestA && b == bestB) targets.push_back(c);
                }
                if (targets.empty()) targets.push_back(s.pac);
                for (int& t : targets)
                    if (t == s.ghost[j]) t = s.pac;
            }
            const double w = 1.0 / static_cast<double>(targets.size());
            for (int t : targets)
                add_uniform_mask(marg[j], argmin_dirs(M, s.ghost[j], t, false), w);
        }
        return compress(product(marg, k), k);
    case GhostRule::G3: {
        std::vector<uint16_t> ties;
        g3_best_score(M, s, ties);
        Dense P{};
        for (uint16_t a : ties)
            P[a] += 1.0 / static_cast<double>(ties.size());
        return compress(P, k);
    }
    case GhostRule::G5: {
        std::vector<uint16_t> ties;
        const int bestS = g3_best_score(M, s, ties);
        const int Scur = voronoi_count(M, s.pac, s.ghost.data(), k);
        Dense P{};
        if (bestS < Scur) {
            for (uint16_t a : ties)
                P[a] += 1.0 / static_cast<double>(ties.size());
            return compress(P, k);
        }
        const int is = nearest_ghost(M, s);
        const uint8_t A = argmin_dirs(M, s.ghost[is], s.pac, false);
        const double wa = 1.0 / __builtin_popcount(A);
        int slots[4], ns = 0;
        for (int j = 0; j < k; j++)
            if (j != is) slots[ns++] = j;
        for (int d = 0; d < 4; d++) {
            if (!(A >> d & 1)) continue;
            int xcell[4], xdir[4];
            xdir[is] = d;
            xcell[is] = M.neighbor(s.ghost[is], d);
            argmin_joint(M, s, slots, ns, xcell, xdir, ties);
            for (uint16_t a : ties)
                P[a] += wa / static_cast<double>(ties.size());
        }
        return compress(P, k);
    }
    }
    throw std::logic_error("team_distribution: bad rule");
}

std::vector<JointProb> epsilon_distribution(const std::vector<JointProb>& base, double eps,
                                            const Maze& M, const State& s) {
    const int k = s.k;
    uint8_t legal[4];
    int deg[4];
    for (int j = 0; j < k; j++) {
        legal[j] = ghost_legal(M, s.ghost[j]);
        deg[j] = __builtin_popcount(legal[j]);
    }
    Dense P{};
    const int N = 1 << (2 * k);
    for (const JointProb& b : base)
        for (int a = 0; a < N; a++) {
            double p = b.p;
            for (int j = 0; j < k && p > 0; j++) {
                const int aj = (a >> (2 * j)) & 3, bj = (b.joint >> (2 * j)) & 3;
                if (!(legal[j] >> aj & 1)) {
                    p = 0;
                    break;
                }
                p *= (aj == bj ? 1.0 - eps : 0.0) + eps / deg[j];
            }
            P[a] += p;
        }
    return compress(P, k);
}

} // namespace pm
