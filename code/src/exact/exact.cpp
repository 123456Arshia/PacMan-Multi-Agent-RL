#include "exact.hpp"

#include "adjacency.hpp"
#include "sim/sha256.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace pm {

static_assert(std::endian::native == std::endian::little,
              "the discounted-optimum file is written in host order (little-endian)");

GhostModel make_ghost_model(const std::string& spec, const Maze& m) {
    const size_t colon = spec.find(':');
    const std::string rule = spec.substr(0, colon);
    if (rule.size() != 2 || rule[0] != 'G' || rule[1] < '0' || rule[1] > '5')
        throw std::invalid_argument("unknown ghost team: " + spec);
    GhostModel g;
    g.name = spec;
    const GhostRule r = static_cast<GhostRule>(rule[1] - '0');
    g.base = [&m, r](const State& s) { return team_distribution(r, m, s); };
    if (colon != std::string::npos) {
        const std::string text = spec.substr(colon + 1);
        size_t used = 0;
        try {
            g.eps = std::stod(text, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used == 0 || used != text.size() || !(g.eps >= 0.0 && g.eps <= 1.0))
            throw std::invalid_argument("bad epsilon in ghost team: " + spec);
    }
    return g;
}

double ValueCurves::rmst(const std::vector<double>& curve, int h) {
    double r = 0;
    for (int t = 0; t < h; t++)
        r += 1.0 - curve.at(t);
    return r;
}

namespace {

// Runs body(p) for p in 0..n-1 in parallel; the first exception is rethrown afterwards.
template <class F> void parallel_for_p(int n, int nt, F body) {
    std::exception_ptr err;
    std::mutex mu;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (int p = 0; p < n; p++) {
        try {
            body(p);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu);
            if (!err) err = std::current_exception();
        }
    }
    if (err) std::rethrow_exception(err);
}

struct Ctx {
    const Maze& m;
    int n;
    size_t N;
    int nt;
    detail::Adjacency adj;
    std::vector<int> start_idx; // state index of each start
    long long default_idx = -1;

    Ctx(const Maze& mz, const ExactOptions& opt)
        : m(mz), n(mz.n()), N(static_cast<size_t>(mz.n()) * mz.n() * mz.n()),
          nt(detail::resolve_threads(opt.threads)), adj(mz) {
        if (opt.H < 0) throw std::invalid_argument("exact: negative horizon");
        if (opt.starts) {
            if (opt.starts->k != 2) throw std::invalid_argument("exact: start set must have k=2");
            for (const State& s : opt.starts->starts)
                start_idx.push_back(static_cast<int>(idx(s.pac, s.ghost[0], s.ghost[1])));
        }
        if (mz.pac_start() >= 0 && mz.ghost_starts().size() >= 2)
            default_idx = static_cast<long long>(
                idx(mz.pac_start(), mz.ghost_starts()[0], mz.ghost_starts()[1]));
    }
    size_t idx(int p, int a, int b) const {
        return (static_cast<size_t>(p) * n + a) * static_cast<size_t>(n) + b;
    }
    bool valid(int p, int a) const { return m.dist(p, a) >= kMinStartDist; }
};

// Pac-Man option list of a state with combined probabilities.
struct PacOpts {
    int no = 0;
    int cell[5];
    double w[5];
};

inline void pac_opts(const Ctx& c, int p, uint8_t support, double eta, PacOpts& out) {
    out.no = 0;
    const int nl = c.adj.np[p];
    const double cm = (1.0 - eta) / std::popcount(static_cast<unsigned>(support));
    const double cl = eta > 0.0 ? eta / nl : 0.0;
    for (int i = 0; i < nl; i++) {
        const int dir = c.adj.pdir[p][i];
        const double w = ((support >> dir & 1) ? cm : 0.0) + cl;
        if (w == 0.0) continue;
        out.cell[out.no] = c.adj.pcell[p][i];
        out.w[out.no] = w;
        out.no++;
    }
}

// support[s] for every non-terminal state (0 for terminal ones).
std::vector<uint8_t> support_table(const Ctx& c, const PacmanModel& pac) {
    if (!pac.support) throw std::invalid_argument("exact: Pac-Man model without support");
    if (!(pac.eta >= 0.0 && pac.eta <= 1.0)) throw std::invalid_argument("exact: bad eta");
    std::vector<uint8_t> sup(c.N, 0);
    parallel_for_p(c.n, c.nt, [&](int p) {
        const uint8_t legal = pac_legal(c.m, p);
        State s;
        s.k = 2;
        s.pac = p;
        for (int a = 0; a < c.n; a++)
            for (int b = 0; b < c.n; b++) {
                if (p == a || p == b) continue;
                s.ghost[0] = a;
                s.ghost[1] = b;
                const uint8_t x = pac.support(s);
                if (x == 0 || (x & ~legal))
                    throw std::runtime_error("exact: Pac-Man support not a non-empty legal set");
                sup[c.idx(p, a, b)] = x;
            }
    });
    return sup;
}

// Ghost base distributions, stored per p: for each (a, b) a count, then (joint, prob) entries.
struct GhostTable {
    std::vector<std::vector<uint8_t>> cnt, joint;
    std::vector<std::vector<double>> prob;
};

GhostTable ghost_table(const Ctx& c, const GhostModel& g) {
    if (!g.base) throw std::invalid_argument("exact: ghost model without base");
    if (!(g.eps >= 0.0 && g.eps <= 1.0)) throw std::invalid_argument("exact: bad eps");
    GhostTable t;
    t.cnt.resize(c.n);
    t.joint.resize(c.n);
    t.prob.resize(c.n);
    parallel_for_p(c.n, c.nt, [&](int p) {
        auto& cnt = t.cnt[p];
        auto& joint = t.joint[p];
        auto& prob = t.prob[p];
        cnt.assign(static_cast<size_t>(c.n) * c.n, 0);
        State s;
        s.k = 2;
        s.pac = p;
        for (int a = 0; a < c.n; a++)
            for (int b = 0; b < c.n; b++) {
                if (p == a || p == b) continue;
                s.ghost[0] = a;
                s.ghost[1] = b;
                const std::vector<JointProb> d = g.base(s);
                double tot = 0;
                for (const JointProb& e : d) {
                    if (e.joint >= 16 || c.m.neighbor(a, e.joint & 3) < 0 ||
                        c.m.neighbor(b, (e.joint >> 2) & 3) < 0)
                        throw std::runtime_error("exact: ghost distribution has an illegal move");
                    if (e.p <= 0) continue;
                    joint.push_back(static_cast<uint8_t>(e.joint));
                    prob.push_back(e.p);
                    cnt[static_cast<size_t>(a) * c.n + b]++;
                    tot += e.p;
                }
                if (std::fabs(tot - 1.0) > 1e-9)
                    throw std::runtime_error("exact: ghost distribution does not sum to 1");
            }
    });
    return t;
}

struct GEntry {
    int an, bn;
    double w;
};

// Joint ghost replies of state (p, a, b) with probabilities, eps mixture applied.
inline int ghost_entries(const Ctx& c, const GhostTable& gt, double eps, int a, int b,
                         size_t& pos /* running offset in gt.*[p] */, int p, GEntry* out) {
    const int cnt = gt.cnt[p][static_cast<size_t>(a) * c.n + b];
    const uint8_t* J = gt.joint[p].data() + pos;
    const double* P = gt.prob[p].data() + pos;
    pos += cnt;
    if (eps == 0.0) {
        for (int q = 0; q < cnt; q++)
            out[q] = {c.m.neighbor(a, J[q] & 3), c.m.neighbor(b, (J[q] >> 2) & 3), P[q]};
        return cnt;
    }
    const int na = c.adj.ng[a], nb = c.adj.ng[b];
    int m = 0;
    for (int x = 0; x < na; x++)
        for (int y = 0; y < nb; y++) {
            const int d0 = c.adj.gdir[a][x], d1 = c.adj.gdir[b][y];
            double w = 0;
            for (int q = 0; q < cnt; q++) {
                const double f0 = ((J[q] & 3) == d0 ? 1.0 - eps : 0.0) + eps / na;
                const double f1 = (((J[q] >> 2) & 3) == d1 ? 1.0 - eps : 0.0) + eps / nb;
                w += P[q] * f0 * f1;
            }
            if (w > 0) out[m++] = {c.adj.gcell[a][x], c.adj.gcell[b][y], w};
        }
    return m;
}

// Fills curves at horizon h from value(s).
template <class F> void aggregate(const Ctx& c, ValueCurves& vc, int h, F value) {
    std::vector<double> psum(c.n, 0.0), pmin(c.n, std::numeric_limits<double>::infinity()),
        pmax(c.n, -std::numeric_limits<double>::infinity());
    std::vector<long long> pcnt(c.n, 0);
    parallel_for_p(c.n, c.nt, [&](int p) {
        double s = 0, lo = pmin[p], hi = pmax[p];
        long long k = 0;
        for (int a = 0; a < c.n; a++) {
            if (!c.valid(p, a)) continue;
            for (int b = 0; b < c.n; b++) {
                if (!c.valid(p, b)) continue;
                const double v = value(c.idx(p, a, b));
                s += v;
                lo = std::min(lo, v);
                hi = std::max(hi, v);
                k++;
            }
        }
        psum[p] = s;
        pmin[p] = lo;
        pmax[p] = hi;
        pcnt[p] = k;
    });
    double s = 0, lo = std::numeric_limits<double>::infinity(),
           hi = -std::numeric_limits<double>::infinity();
    long long k = 0;
    for (int p = 0; p < c.n; p++) {
        s += psum[p];
        lo = std::min(lo, pmin[p]);
        hi = std::max(hi, pmax[p]);
        k += pcnt[p];
    }
    vc.prot_count = k;
    vc.prot_mean[h] = k ? s / static_cast<double>(k) : 0.0;
    vc.prot_min[h] = lo;
    vc.prot_max[h] = hi;
    if (!c.start_idx.empty()) {
        double ss = 0;
        for (size_t i = 0; i < c.start_idx.size(); i++) {
            const double v = value(static_cast<size_t>(c.start_idx[i]));
            vc.start_values[h][i] = v;
            ss += v;
        }
        vc.start_mean[h] = ss / static_cast<double>(c.start_idx.size());
    }
    if (c.default_idx >= 0) vc.default_value[h] = value(static_cast<size_t>(c.default_idx));
}

void init_curves(const Ctx& c, ValueCurves& vc, int H) {
    vc.H = H;
    vc.prot_mean.assign(H + 1, 0.0);
    vc.prot_min.assign(H + 1, 0.0);
    vc.prot_max.assign(H + 1, 0.0);
    if (!c.start_idx.empty()) {
        vc.start_mean.assign(H + 1, 0.0);
        vc.start_values.assign(H + 1, std::vector<double>(c.start_idx.size(), 0.0));
    }
    if (c.default_idx >= 0) vc.default_value.assign(H + 1, 0.0);
}

} // namespace

ValueCurves evaluate_policy(const Maze& m, const PacmanModel& pac, const GhostModel& ghosts,
                            const ExactOptions& opt) {
    const Ctx c(m, opt);
    const std::vector<uint8_t> sup = support_table(c, pac);
    const GhostTable gt = ghost_table(c, ghosts);
    const double eta = pac.eta, eps = ghosts.eps;
    ValueCurves vc;
    init_curves(c, vc, opt.H);
    std::vector<double> V(c.N, 0.0), NV(c.N, 0.0);
    for (int p = 0; p < c.n; p++)
        for (int a = 0; a < c.n; a++) {
            V[c.idx(p, a, p)] = 1.0;
            V[c.idx(p, p, a)] = 1.0;
        }
    NV = V;
    aggregate(c, vc, 0, [&](size_t s) { return V[s]; });
    for (int h = 1; h <= opt.H; h++) {
        parallel_for_p(c.n, c.nt, [&](int p) {
            size_t pos = 0;
            PacOpts po;
            GEntry ge[16];
            for (int a = 0; a < c.n; a++)
                for (int b = 0; b < c.n; b++) {
                    if (p == a || p == b) continue;
                    const size_t s = c.idx(p, a, b);
                    pac_opts(c, p, sup[s], eta, po);
                    const int ne = ghost_entries(c, gt, eps, a, b, pos, p, ge);
                    double v = 0;
                    for (int i = 0; i < po.no; i++) {
                        const int o = po.cell[i];
                        double vo = 0;
                        for (int q = 0; q < ne; q++) {
                            const double x =
                                (captures(p, o, a, ge[q].an) || captures(p, o, b, ge[q].bn))
                                    ? 1.0
                                    : V[c.idx(o, ge[q].an, ge[q].bn)];
                            vo += ge[q].w * x;
                        }
                        v += po.w[i] * vo;
                    }
                    NV[s] = v;
                }
        });
        std::swap(V, NV);
        aggregate(c, vc, h, [&](size_t s) { return V[s]; });
    }
    return vc;
}

RoptResult solve_ropt(const Maze& m, const PacmanModel& pac, const ExactOptions& opt) {
    const Ctx c(m, opt);
    const std::vector<uint8_t> sup = support_table(c, pac);
    const double eta = pac.eta;
    RoptResult r;
    init_curves(c, r.value, opt.H);
    r.surv_prot_mean.assign(opt.H + 1, 0.0);
    r.surv_start_mean.assign(opt.H + 1, 0.0);
    r.frac_surv_gt0_unordered.assign(opt.H + 1, 0.0);
    // Survival E = 1 - V: 1 for non-terminal states at h = 0, 0 for terminal ones.
    std::vector<double> E(c.N, 1.0), NE;
    for (int p = 0; p < c.n; p++)
        for (int a = 0; a < c.n; a++) {
            E[c.idx(p, a, p)] = 0.0;
            E[c.idx(p, p, a)] = 0.0;
        }
    NE = E;
    auto report = [&](int h) {
        aggregate(c, r.value, h, [&](size_t s) { return 1.0 - E[s]; });
        ValueCurves tmp;
        init_curves(c, tmp, 0);
        aggregate(c, tmp, 0, [&](size_t s) { return E[s]; });
        r.surv_prot_mean[h] = tmp.prot_mean[0];
        if (!tmp.start_mean.empty()) r.surv_start_mean[h] = tmp.start_mean[0];
        std::vector<long long> pos(c.n, 0), tot(c.n, 0);
        parallel_for_p(c.n, c.nt, [&](int p) {
            for (int a = 0; a < c.n; a++) {
                if (!c.valid(p, a)) continue;
                for (int b = a; b < c.n; b++) {
                    if (!c.valid(p, b)) continue;
                    tot[p]++;
                    pos[p] += E[c.idx(p, a, b)] > 0;
                }
            }
        });
        long long ps = 0, ts = 0;
        for (int p = 0; p < c.n; p++) {
            ps += pos[p];
            ts += tot[p];
        }
        r.frac_surv_gt0_unordered[h] = ts ? static_cast<double>(ps) / static_cast<double>(ts) : 0;
    };
    report(0);
    for (int h = 1; h <= opt.H; h++) {
        parallel_for_p(c.n, c.nt, [&](int p) {
            PacOpts po;
            for (int a = 0; a < c.n; a++)
                for (int b = 0; b < c.n; b++) {
                    if (p == a || p == b) continue;
                    const size_t s = c.idx(p, a, b);
                    pac_opts(c, p, sup[s], eta, po);
                    double best = std::numeric_limits<double>::infinity();
                    for (int x = 0; x < c.adj.ng[a]; x++) {
                        const int an = c.adj.gcell[a][x];
                        for (int y = 0; y < c.adj.ng[b]; y++) {
                            const int bn = c.adj.gcell[b][y];
                            double v = 0;
                            for (int i = 0; i < po.no; i++) {
                                const int o = po.cell[i];
                                if (!(captures(p, o, a, an) || captures(p, o, b, bn)))
                                    v += po.w[i] * E[c.idx(o, an, bn)];
                            }
                            if (v < best) best = v;
                        }
                    }
                    NE[s] = best;
                }
        });
        std::swap(E, NE);
        report(h);
    }
    return r;
}

namespace {

class DiscWriter {
public:
    DiscWriter(const std::string& path, const std::string& header) : path_(path) {
        f_.open(path, std::ios::binary | std::ios::trunc);
        if (!f_) throw std::runtime_error("cannot write " + path);
        put(header.data(), header.size());
    }
    void put(const void* data, size_t len) {
        f_.write(static_cast<const char*>(data), static_cast<std::streamsize>(len));
        if (!f_) throw std::runtime_error("write failed: " + path_);
        sha_.update(data, len);
    }
    std::string finish() {
        const std::string hex = sha_.hex_digest();
        const std::string footer = "sha256 " + hex + "\n";
        f_.write(footer.data(), static_cast<std::streamsize>(footer.size()));
        f_.close();
        if (!f_) throw std::runtime_error("write failed: " + path_);
        return hex;
    }

private:
    std::string path_;
    std::ofstream f_;
    Sha256 sha_;
};

} // namespace

DiscResult solve_discounted(const Maze& m, const PacmanModel& pac, const ExactOptions& opt,
                            const DiscOptions& dopt) {
    const Ctx c(m, opt);
    if (!(dopt.gamma > 0.0 && dopt.gamma <= 1.0)) throw std::invalid_argument("disc: bad gamma");
    if (!(dopt.tol >= 0.0)) throw std::invalid_argument("disc: bad tol");
    std::vector<char> store(opt.H + 1, 0);
    std::vector<int> stored;
    if (dopt.store_h.empty()) {
        for (int h = 1; h <= opt.H; h++)
            store[h] = 1;
    } else {
        for (int h : dopt.store_h) {
            if (h < 1 || h > opt.H) throw std::invalid_argument("disc: stored h out of range");
            store[h] = 1;
        }
    }
    for (int h = 1; h <= opt.H; h++)
        if (store[h]) stored.push_back(h);

    const std::vector<uint8_t> sup = support_table(c, pac);
    const double eta = pac.eta, gamma = dopt.gamma, tol = dopt.tol;
    DiscResult res;
    init_curves(c, res.value, opt.H);
    init_curves(c, res.capture, opt.H);
    init_curves(c, res.mean_min_T, opt.H);

    std::vector<double> V(c.N, 0.0), C(c.N, 0.0), M(c.N, 0.0);
    for (int p = 0; p < c.n; p++)
        for (int a = 0; a < c.n; a++)
            for (size_t s : {c.idx(p, a, p), c.idx(p, p, a)}) {
                V[s] = 1.0;
                C[s] = 1.0;
            }
    std::vector<double> NV = V, NC = C, NM = M;
    std::vector<uint16_t> mask(c.N, 0);

    std::unique_ptr<DiscWriter> out;
    const size_t block_bytes = 4 + c.N * (sizeof(double) + sizeof(uint16_t));
    if (!dopt.out_path.empty()) {
        std::ostringstream hd;
        char g[64], t[64];
        std::snprintf(g, sizeof g, "%.17g", gamma);
        std::snprintf(t, sizeof t, "%.17g", tol);
        hd << "pm-disc v1\n"
           << "map " << m.name() << "\n"
           << "map_sha256 " << m.file_sha256() << "\n"
           << "n " << c.n << "\n"
           << "k 2\n"
           << "H " << opt.H << "\n"
           << "gamma " << g << "\n"
           << "tol " << t << "\n"
           << "pacman " << (dopt.pacman_spec.empty() ? pac.name : dopt.pacman_spec) << "\n"
           << "p5_hash " << (dopt.p5_hash.empty() ? "-" : dopt.p5_hash) << "\n"
           << "layout (p*n+g0)*n+g1\n"
           << "joint_index a0+4*a1\n"
           << "value_type f64le\n"
           << "mask_type u16le\n"
           << "stored_h ";
        for (size_t i = 0; i < stored.size(); i++)
            hd << (i ? "," : "") << stored[i];
        hd << "\nblock_bytes " << block_bytes << "\nend_header\n";
        out = std::make_unique<DiscWriter>(dopt.out_path, hd.str());
    }

    aggregate(c, res.value, 0, [&](size_t s) { return V[s]; });
    aggregate(c, res.capture, 0, [&](size_t s) { return C[s]; });
    aggregate(c, res.mean_min_T, 0, [&](size_t s) { return M[s]; });
    for (int h = 1; h <= opt.H; h++) {
        parallel_for_p(c.n, c.nt, [&](int p) {
            PacOpts po;
            for (int a = 0; a < c.n; a++)
                for (int b = 0; b < c.n; b++) {
                    const size_t s = c.idx(p, a, b);
                    if (p == a || p == b) {
                        mask[s] = 0;
                        continue;
                    }
                    pac_opts(c, p, sup[s], eta, po);
                    double q[16], qc[16], qm[16];
                    int jid[16], nj = 0;
                    double best = -std::numeric_limits<double>::infinity();
                    for (int x = 0; x < c.adj.ng[a]; x++) {
                        const int an = c.adj.gcell[a][x];
                        for (int y = 0; y < c.adj.ng[b]; y++) {
                            const int bn = c.adj.gcell[b][y];
                            double v = 0, vc = 0, vm = 0;
                            for (int i = 0; i < po.no; i++) {
                                const int o = po.cell[i];
                                if (captures(p, o, a, an) || captures(p, o, b, bn)) {
                                    v += po.w[i];
                                    vc += po.w[i];
                                } else {
                                    const size_t t = c.idx(o, an, bn);
                                    v += po.w[i] * gamma * V[t];
                                    vc += po.w[i] * C[t];
                                    vm += po.w[i] * M[t];
                                }
                            }
                            q[nj] = v;
                            qc[nj] = vc;
                            qm[nj] = vm;
                            jid[nj] = c.adj.gdir[a][x] + 4 * c.adj.gdir[b][y];
                            nj++;
                            if (v > best) best = v;
                        }
                    }
                    uint16_t mk = 0;
                    double sc = 0, sm = 0;
                    int cnt = 0;
                    for (int j = 0; j < nj; j++)
                        if (q[j] >= best - tol) {
                            mk = static_cast<uint16_t>(mk | (1u << jid[j]));
                            sc += qc[j];
                            sm += qm[j];
                            cnt++;
                        }
                    NV[s] = best;
                    NC[s] = sc / cnt;
                    NM[s] = 1.0 + sm / cnt;
                    mask[s] = mk;
                }
        });
        std::swap(V, NV);
        std::swap(C, NC);
        std::swap(M, NM);
        aggregate(c, res.value, h, [&](size_t s) { return V[s]; });
        aggregate(c, res.capture, h, [&](size_t s) { return C[s]; });
        aggregate(c, res.mean_min_T, h, [&](size_t s) { return M[s]; });
        if (out && store[h]) {
            const int32_t hh = h;
            out->put(&hh, sizeof hh);
            out->put(V.data(), c.N * sizeof(double));
            out->put(mask.data(), c.N * sizeof(uint16_t));
        }
    }
    if (out) res.file_sha256 = out->finish();
    return res;
}

DiscFile::DiscFile(const std::string& path) : path_(path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string line;
    if (!std::getline(f, line) || line != "pm-disc v1")
        throw std::runtime_error(path + ": not a pm-disc v1 file");
    bool ended = false;
    while (std::getline(f, line)) {
        if (line == "end_header") {
            ended = true;
            break;
        }
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) throw std::runtime_error(path + ": bad header line");
        kv_.emplace_back(line.substr(0, sp), line.substr(sp + 1));
    }
    if (!ended) throw std::runtime_error(path + ": header not terminated");
    header_bytes_ = static_cast<size_t>(f.tellg());
    n_ = std::stoi(header("n"));
    H_ = std::stoi(header("H"));
    block_bytes_ = std::stoull(header("block_bytes"));
    std::istringstream hs(header("stored_h"));
    std::string tok;
    while (std::getline(hs, tok, ','))
        if (!tok.empty()) stored_h_.push_back(std::stoi(tok));
    const size_t N = static_cast<size_t>(n_) * n_ * n_;
    if (block_bytes_ != 4 + N * 10) throw std::runtime_error(path + ": bad block size");
    const size_t size = std::filesystem::file_size(path);
    const size_t footer = 7 + 64 + 1;
    if (size != header_bytes_ + stored_h_.size() * block_bytes_ + footer)
        throw std::runtime_error(path + ": unexpected file size");
    f.seekg(static_cast<std::streamoff>(size - footer));
    std::getline(f, line);
    if (line.rfind("sha256 ", 0) != 0) throw std::runtime_error(path + ": missing footer");
    footer_sha256_ = line.substr(7);
}

const std::string& DiscFile::header(const std::string& key) const {
    for (const auto& [k, v] : kv_)
        if (k == key) return v;
    throw std::runtime_error(path_ + ": header has no key " + key);
}

void DiscFile::read(int h, std::vector<double>* value, std::vector<uint16_t>* mask) const {
    const auto it = std::find(stored_h_.begin(), stored_h_.end(), h);
    if (it == stored_h_.end())
        throw std::runtime_error(path_ + ": horizon " + std::to_string(h) + " not stored");
    const size_t i = static_cast<size_t>(it - stored_h_.begin());
    const size_t N = static_cast<size_t>(n_) * n_ * n_;
    std::ifstream f(path_, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(header_bytes_ + i * block_bytes_));
    int32_t hh = 0;
    f.read(reinterpret_cast<char*>(&hh), sizeof hh);
    if (!f || hh != h) throw std::runtime_error(path_ + ": block header mismatch");
    if (value) {
        value->resize(N);
        f.read(reinterpret_cast<char*>(value->data()), static_cast<std::streamsize>(N * 8));
    } else {
        f.seekg(static_cast<std::streamoff>(N * 8), std::ios::cur);
    }
    if (mask) {
        mask->resize(N);
        f.read(reinterpret_cast<char*>(mask->data()), static_cast<std::streamsize>(N * 2));
    }
    if (!f) throw std::runtime_error(path_ + ": short read");
}

bool DiscFile::verify() const {
    const size_t size = std::filesystem::file_size(path_);
    const size_t body = size - (7 + 64 + 1);
    std::ifstream f(path_, std::ios::binary);
    Sha256 sha;
    std::vector<char> buf(1 << 20);
    size_t left = body;
    while (left > 0) {
        const size_t take = std::min(left, buf.size());
        f.read(buf.data(), static_cast<std::streamsize>(take));
        if (!f) return false;
        sha.update(buf.data(), take);
        left -= take;
    }
    return sha.hex_digest() == footer_sha256_;
}

} // namespace pm
