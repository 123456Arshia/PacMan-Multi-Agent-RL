#include "sim_table.hpp"

#include "adjacency.hpp"
#include "p5.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace pm {

const char* evader_set_name(EvaderSet e) {
    return e == EvaderSet::All ? "all" : "p5";
}

EvaderSet parse_evader_set(const std::string& s) {
    if (s == "all") return EvaderSet::All;
    if (s == "p5") return EvaderSet::P5;
    throw std::invalid_argument("unknown evader set '" + s + "' (all|p5)");
}

std::vector<uint8_t> p5_support_table(const Maze& m, const ForcedTable& w, int threads) {
    const int n = m.n();
    const int nt = detail::resolve_threads(threads);
    std::vector<uint8_t> sup(static_cast<size_t>(n) * n * n, 0);
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (int p = 0; p < n; p++) {
        State s;
        s.k = 2;
        s.pac = p;
        const uint8_t legal = pac_legal(m, p);
        for (int a = 0; a < n; a++) {
            for (int b = a; b < n; b++) {
                uint8_t v = legal;
                if (p != a && p != b) {
                    s.ghost[0] = a;
                    s.ghost[1] = b;
                    v = p5_support(m, w, s);
                }
                sup[(static_cast<size_t>(p) * n + a) * n + b] = v;
                sup[(static_cast<size_t>(p) * n + b) * n + a] = v;
            }
        }
    }
    return sup;
}

namespace {

inline size_t canon_index(int n, int p, int a, int b) {
    if (a > b) std::swap(a, b);
    return (static_cast<size_t>(p) * n + a) * static_cast<size_t>(n) + b;
}

} // namespace

SimTable SimTable::build(const Maze& m, EvaderSet evader, const std::vector<uint8_t>* support,
                         int threads) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n = m.n();
    if ((evader == EvaderSet::P5) != (support != nullptr))
        throw std::invalid_argument("SimTable::build: support table is for EvaderSet::P5 only");
    if (support && support->size() != static_cast<size_t>(n) * n * n)
        throw std::invalid_argument("SimTable::build: support table size mismatch");
    const int nt = detail::resolve_threads(threads);
    const detail::Adjacency adj(m);
    SimTable T;
    T.n_ = n;
    T.evader_ = evader;
    T.map_name_ = m.name();
    T.map_sha256_ = m.file_sha256();
    T.t_.assign(static_cast<size_t>(n) * n * n, 0); // 0 = terminal or not (yet) set
    uint16_t* w = T.t_.data();
    const uint8_t* sup = support ? support->data() : nullptr;

    // row_prev[o * n + x] != 0: some entry (o, x, *) (either slot) was set in the previous sweep.
    std::vector<uint8_t> row_prev(static_cast<size_t>(n) * n, 1), row_next(row_prev.size(), 0);

    int t = 0;
    long long changed = 1;
    while (changed) {
        t++;
        if (t >= SimTable::kNotForced) throw std::runtime_error("sim table: too many sweeps");
        changed = 0;
        const uint16_t tt = static_cast<uint16_t>(t);
        std::fill(row_next.begin(), row_next.end(), uint8_t(0));
        uint8_t* rn = row_next.data();
        const uint8_t* rp = row_prev.data();
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : changed) num_threads(nt)
        for (int p = 0; p < n; p++) {
            for (int a = 0; a < n; a++) {
                if (p == a) continue;
                // Exact pruning: a successor (o, an, bn) set in the previous sweep marked row
                // (o, an) (and (o, bn)); no marked row among the successors' rows => nothing new.
                bool any_row = false;
                for (int i = 0; i < adj.np[p] && !any_row; i++)
                    for (int x = 0; x < adj.ng[a]; x++)
                        if (rp[static_cast<size_t>(adj.pcell[p][i]) * n + adj.gcell[a][x]]) {
                            any_row = true;
                            break;
                        }
                if (!any_row) continue;
                for (int b = a; b < n; b++) {
                    if (p == b) continue;
                    const size_t s = (static_cast<size_t>(p) * n + a) * n + b;
                    if (std::atomic_ref<uint16_t>(w[s]).load(std::memory_order_relaxed)) continue;
                    const uint8_t opts = sup ? sup[s] : uint8_t(0x1f);
                    bool found = false;
                    for (int x = 0; x < adj.ng[a] && !found; x++) {
                        const int an = adj.gcell[a][x];
                        for (int y = 0; y < adj.ng[b]; y++) {
                            const int bn = adj.gcell[b][y];
                            bool good = true;
                            for (int i = 0; i < adj.np[p]; i++) {
                                if (!(opts >> adj.pdir[p][i] & 1)) continue;
                                const int o = adj.pcell[p][i];
                                if (captures(p, o, a, an) || captures(p, o, b, bn)) continue;
                                const uint16_t v =
                                    std::atomic_ref<uint16_t>(w[canon_index(n, o, an, bn)])
                                        .load(std::memory_order_relaxed);
                                // Entries set in this sweep hold t and are ignored (Jacobi).
                                if (v == 0 || v >= tt) {
                                    good = false;
                                    break;
                                }
                            }
                            if (good) {
                                found = true;
                                break;
                            }
                        }
                    }
                    if (found) {
                        std::atomic_ref<uint16_t>(w[s]).store(tt, std::memory_order_relaxed);
                        std::atomic_ref<uint8_t>(rn[static_cast<size_t>(p) * n + a])
                            .store(1, std::memory_order_relaxed);
                        std::atomic_ref<uint8_t>(rn[static_cast<size_t>(p) * n + b])
                            .store(1, std::memory_order_relaxed);
                        changed++;
                    }
                }
            }
        }
        row_prev.swap(row_next);
    }
    T.sweeps_ = t - 1;

#pragma omp parallel for schedule(static) num_threads(nt)
    for (int p = 0; p < n; p++) {
        for (int a = 0; a < n; a++) {
            for (int b = a; b < n; b++) {
                const size_t s = (static_cast<size_t>(p) * n + a) * n + b;
                if (p != a && p != b && w[s] == 0) w[s] = SimTable::kNotForced;
                w[(static_cast<size_t>(p) * n + b) * n + a] = w[s];
            }
        }
    }
    T.build_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return T;
}

void SimTable::save(const std::string& path) const {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + tmp);
        f << "pm-simtable-v1 " << kSimTableSolver << ' ' << evader_set_name(evader_) << ' '
          << map_name_ << ' ' << map_sha256_ << ' ' << n_ << ' ' << sweeps_ << '\n';
        // The repository targets little-endian hosts (as the pm-disc label files do).
        f.write(reinterpret_cast<const char*>(t_.data()),
                static_cast<std::streamsize>(t_.size() * sizeof(uint16_t)));
        f.close();
        if (!f) throw std::runtime_error("cannot write " + tmp);
    }
    std::filesystem::rename(tmp, path);
}

SimTable SimTable::load(const std::string& path, const Maze& m, EvaderSet evader) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::string line;
    std::getline(f, line);
    std::istringstream hs(line);
    std::string magic, solver, ev, name, sha;
    int n = 0, sweeps = 0;
    if (!(hs >> magic >> solver >> ev >> name >> sha >> n >> sweeps) || magic != "pm-simtable-v1")
        throw std::runtime_error(path + ": not a pm-simtable-v1 file");
    if (solver != kSimTableSolver) throw std::runtime_error(path + ": solver " + solver);
    if (ev != evader_set_name(evader)) throw std::runtime_error(path + ": evader set " + ev);
    if (name != m.name() || sha != m.file_sha256() || n != m.n())
        throw std::runtime_error(path + ": table built for another map");
    SimTable T;
    T.n_ = n;
    T.evader_ = evader;
    T.sweeps_ = sweeps;
    T.map_name_ = name;
    T.map_sha256_ = sha;
    T.t_.resize(static_cast<size_t>(n) * n * n);
    f.read(reinterpret_cast<char*>(T.t_.data()),
           static_cast<std::streamsize>(T.t_.size() * sizeof(uint16_t)));
    if (f.gcount() != static_cast<std::streamsize>(T.t_.size() * sizeof(uint16_t)))
        throw std::runtime_error(path + ": truncated");
    return T;
}

std::string sim_table_cache_path(const std::string& cache_dir, const Maze& m, EvaderSet evader) {
    return cache_dir + "/" + m.name() + "." + m.file_sha256().substr(0, 12) + "." +
           evader_set_name(evader) + ".simtable";
}

SimTable load_or_build_sim_table(const Maze& m, EvaderSet evader, const std::string& cache_dir,
                                 const ForcedTable* w, int threads, bool* built) {
    const std::string path = sim_table_cache_path(cache_dir, m, evader);
    if (built) *built = false;
    if (std::filesystem::exists(path)) return SimTable::load(path, m, evader);
    SimTable t;
    if (evader == EvaderSet::P5) {
        if (!w) throw std::invalid_argument("load_or_build_sim_table: P5 build needs the W table");
        const std::vector<uint8_t> sup = p5_support_table(m, *w, threads);
        t = SimTable::build(m, evader, &sup, threads);
    } else {
        t = SimTable::build(m, evader, nullptr, threads);
    }
    std::filesystem::create_directories(cache_dir);
    t.save(path);
    if (built) *built = true;
    return t;
}

uint8_t evader_options(const Maze& m, EvaderSet evader, const ForcedTable* w, const State& s) {
    if (evader == EvaderSet::All) return pac_legal(m, s.pac);
    if (!w) throw std::invalid_argument("evader_options: P5 needs the W table");
    return p5_support(m, *w, s);
}

JointEval sim_joint_eval(const Maze& m, const SimTable& t, const State& s, uint8_t options) {
    if (s.k != 2) throw std::invalid_argument("sim_joint_eval: k must be 2");
    const int p = s.pac, a = s.ghost[0], b = s.ghost[1];
    if (p == a || p == b) throw std::invalid_argument("sim_joint_eval: terminal state");
    const uint8_t legal_p = pac_legal(m, p);
    if ((options & legal_p) == 0 || (options & ~legal_p) != 0)
        throw std::invalid_argument("sim_joint_eval: bad option mask");
    JointEval e;
    const uint16_t v = t.at(p, a, b);
    e.T = v == SimTable::kNotForced ? kSimInf : v;
    for (int j = 0; j < 16; j++) {
        const int an = m.neighbor(a, j & 3), bn = m.neighbor(b, j >> 2);
        if (an < 0 || bn < 0) {
            e.worst[j] = -1;
            continue;
        }
        e.legal |= uint16_t(1u << j);
        int worst = 0;
        for (int d = 0; d < 5; d++) {
            if (!(options >> d & 1)) continue;
            const int o = m.neighbor(p, d);
            if (captures(p, o, a, an) || captures(p, o, b, bn)) continue;
            const uint16_t x = t.at(o, an, bn);
            const int xv = x == SimTable::kNotForced ? kSimInf : x;
            if (xv > worst) worst = xv;
        }
        e.worst[j] = worst;
        if (e.T < kSimInf && worst == e.T - 1) e.optimal |= uint16_t(1u << j);
    }
    return e;
}

SimTableStats sim_table_stats(const Maze& m, const SimTable& t, const std::vector<uint8_t>* support,
                              int threads) {
    const int n = m.n();
    const int nt = detail::resolve_threads(threads);
    long long prot = 0, prot_forced = 0, prot_le90 = 0, all = 0, all_forced = 0;
    long long prot_sum = 0, opt_all = 0, opt_prot = 0, legal_all = 0;
    int prot_max = 0, all_max = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)                                      \
    reduction(+ : prot, prot_forced, prot_le90, all, all_forced, prot_sum, opt_all, opt_prot,      \
                  legal_all) reduction(max : prot_max, all_max)
    for (int p = 0; p < n; p++) {
        State s;
        s.k = 2;
        s.pac = p;
        for (int a = 0; a < n; a++) {
            if (a == p) continue;
            const bool va = m.dist(p, a) >= kMinStartDist;
            for (int b = 0; b < n; b++) {
                if (b == p) continue;
                const bool valid = va && m.dist(p, b) >= kMinStartDist;
                const uint16_t v = t.at(p, a, b);
                all++;
                if (valid) prot++;
                if (v == SimTable::kNotForced) continue;
                all_forced++;
                all_max = std::max<int>(all_max, v);
                s.ghost[0] = a;
                s.ghost[1] = b;
                const uint8_t opts =
                    support ? (*support)[t.index(p, a, b)] : pac_legal(m, p);
                const JointEval e = sim_joint_eval(m, t, s, opts);
                const int no = __builtin_popcount(e.optimal);
                opt_all += no;
                legal_all += __builtin_popcount(e.legal);
                if (valid) {
                    prot_forced++;
                    if (v <= 90) prot_le90++;
                    prot_sum += v;
                    prot_max = std::max<int>(prot_max, v);
                    opt_prot += no;
                }
            }
        }
    }
    SimTableStats st;
    st.prot = prot;
    st.prot_forced = prot_forced;
    st.prot_le90 = prot_le90;
    st.all = all;
    st.all_forced = all_forced;
    st.prot_mean_T = prot_forced ? double(prot_sum) / double(prot_forced) : 0.0;
    st.prot_max_T = prot_max;
    st.all_max_T = all_max;
    st.all_mean_optimal = all_forced ? double(opt_all) / double(all_forced) : 0.0;
    st.prot_mean_optimal = prot_forced ? double(opt_prot) / double(prot_forced) : 0.0;
    st.all_mean_legal = all_forced ? double(legal_all) / double(all_forced) : 0.0;
    return st;
}

TableCompare compare_tables(const Maze& m, const std::vector<uint16_t>& lo,
                            const std::vector<uint16_t>& hi) {
    const int n = m.n();
    if (lo.size() != static_cast<size_t>(n) * n * n || hi.size() != lo.size())
        throw std::invalid_argument("compare_tables: size mismatch");
    TableCompare c;
    long long pg = 0, ag = 0, pboth = 0, aboth = 0;
    for (int p = 0; p < n; p++)
        for (int a = 0; a < n; a++) {
            if (a == p) continue;
            const bool va = m.dist(p, a) >= kMinStartDist;
            for (int b = 0; b < n; b++) {
                if (b == p) continue;
                const bool valid = va && m.dist(p, b) >= kMinStartDist;
                const size_t i = (static_cast<size_t>(p) * n + a) * n + b;
                const uint16_t l = lo[i], h = hi[i]; // kNotForced = 65535 = infinity
                if (l > h) c.violations++;
                const bool lf = l != UINT16_MAX, hf = h != UINT16_MAX;
                c.all++;
                c.all_lo_forced += lf;
                c.all_hi_forced += hf;
                if (lf && l == h) c.all_equal++;
                if (lf && hf) {
                    aboth++;
                    ag += h - l;
                    c.all_max_gap = std::max<int>(c.all_max_gap, h - l);
                }
                if (!valid) continue;
                c.prot++;
                c.prot_lo_forced += lf;
                c.prot_hi_forced += hf;
                if (lf && l == h) c.prot_equal++;
                if (lf && hf) {
                    pboth++;
                    pg += h - l;
                    c.prot_max_gap = std::max<int>(c.prot_max_gap, h - l);
                }
            }
        }
    c.prot_mean_gap = pboth ? double(pg) / double(pboth) : 0.0;
    c.all_mean_gap = aboth ? double(ag) / double(aboth) : 0.0;
    return c;
}

} // namespace pm
