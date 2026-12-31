#include "forced_table.hpp"

#include "adjacency.hpp"
#include "sim/game.hpp"
#include "sim/sha256.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace pm {

namespace {

inline size_t canon_index(int n, int p, int a, int b) {
    if (a > b) std::swap(a, b);
    return (static_cast<size_t>(p) * n + a) * static_cast<size_t>(n) + b;
}

} // namespace

ForcedTable ForcedTable::build(const Maze& m, int threads) {
    const auto t0 = std::chrono::steady_clock::now();
    const int n = m.n();
    const int nt = detail::resolve_threads(threads);
    const detail::Adjacency adj(m);
    ForcedTable T;
    T.n_ = n;
    T.map_name_ = m.name();
    T.map_sha256_ = m.file_sha256();
    T.w_.assign(static_cast<size_t>(n) * n * n, 0); // 0 = terminal or not (yet) set
    uint16_t* w = T.w_.data();

    int t = 0;
    long long changed = 1;
    while (changed) {
        t++;
        if (t >= ForcedTable::kNotForced) throw std::runtime_error("forced table: too many sweeps");
        changed = 0;
        const uint16_t tt = static_cast<uint16_t>(t);
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : changed) num_threads(nt)
        for (int p = 0; p < n; p++) {
            for (int a = 0; a < n; a++) {
                for (int b = a; b < n; b++) {
                    if (p == a || p == b) continue;
                    const size_t s = (static_cast<size_t>(p) * n + a) * n + b;
                    if (std::atomic_ref<uint16_t>(w[s]).load(std::memory_order_relaxed)) continue;
                    bool good = true;
                    for (int i = 0; i < adj.np[p] && good; i++) {
                        const int o = adj.pcell[p][i];
                        bool any = false;
                        for (int x = 0; x < adj.ng[a] && !any; x++) {
                            const int an = adj.gcell[a][x];
                            const bool ca = captures(p, o, a, an);
                            for (int y = 0; y < adj.ng[b]; y++) {
                                const int bn = adj.gcell[b][y];
                                if (ca || captures(p, o, b, bn)) {
                                    any = true;
                                    break;
                                }
                                const uint16_t v =
                                    std::atomic_ref<uint16_t>(w[canon_index(n, o, an, bn)])
                                        .load(std::memory_order_relaxed);
                                // Entries set in this sweep hold t and are ignored (Jacobi).
                                if (v != 0 && v < tt) {
                                    any = true;
                                    break;
                                }
                            }
                        }
                        if (!any) good = false;
                    }
                    if (good) {
                        std::atomic_ref<uint16_t>(w[s]).store(tt, std::memory_order_relaxed);
                        changed++;
                    }
                }
            }
        }
    }
    T.sweeps_ = t - 1;

    // Unset non-terminal entries are not forced; then mirror to the full symmetric table.
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int p = 0; p < n; p++) {
        for (int a = 0; a < n; a++) {
            for (int b = a; b < n; b++) {
                const size_t s = (static_cast<size_t>(p) * n + a) * n + b;
                if (p != a && p != b && w[s] == 0) w[s] = ForcedTable::kNotForced;
                w[(static_cast<size_t>(p) * n + b) * n + a] = w[s];
            }
        }
    }
    T.hash_ = forced_table_hash(T.map_sha256_, n, T.w_);
    T.stats_ = forced_table_stats(m, T.w_);
    T.build_seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return T;
}

std::string forced_table_hash(const std::string& map_sha256, int n,
                              const std::vector<uint16_t>& w) {
    if (w.size() != static_cast<size_t>(n) * n * n)
        throw std::invalid_argument("forced_table_hash: size mismatch");
    Sha256 h;
    h.update(map_sha256 + "|" + std::to_string(n) + "|" + kForcedTableSolver);
    std::vector<uint8_t> buf(2 * static_cast<size_t>(n));
    for (int p = 0; p < n; p++) {
        for (int a = 0; a < n; a++) {
            size_t len = 0;
            const size_t base = (static_cast<size_t>(p) * n + a) * n;
            for (int b = a; b < n; b++) {
                const uint16_t v = w[base + b];
                buf[len++] = static_cast<uint8_t>(v & 0xff);
                buf[len++] = static_cast<uint8_t>(v >> 8);
            }
            h.update(buf.data(), len);
        }
    }
    return h.hex_digest();
}

ForcedTableStats forced_table_stats(const Maze& m, const std::vector<uint16_t>& w) {
    const int n = m.n();
    std::vector<long long> hist(65536, 0);
    ForcedTableStats st;
    for (int p = 0; p < n; p++)
        for (int a = 0; a < n; a++) {
            if (m.dist(p, a) < kMinStartDist) continue;
            for (int b = 0; b < n; b++) {
                if (m.dist(p, b) < kMinStartDist) continue;
                st.valid_ordered++;
                const uint16_t v = w[(static_cast<size_t>(p) * n + a) * n + b];
                if (v != ForcedTable::kNotForced && v != ForcedTable::kTerminal) {
                    st.forced++;
                    hist[v]++;
                }
            }
        }
    auto quantile = [&](double fr) {
        const long long need =
            static_cast<long long>(std::ceil(fr * static_cast<double>(st.forced)));
        long long acc = 0;
        for (int t = 0; t < 65536; t++) {
            acc += hist[t];
            if (acc >= need) return t;
        }
        return -1;
    };
    double sum = 0;
    for (int t = 0; t < 65536; t++)
        if (hist[t]) {
            sum += static_cast<double>(t) * static_cast<double>(hist[t]);
            st.max_T = t;
        }
    st.mean_T = st.forced ? sum / static_cast<double>(st.forced) : 0.0;
    st.median_T = st.forced ? quantile(0.5) : 0;
    st.p90_T = st.forced ? quantile(0.9) : 0;
    return st;
}

namespace {

// The checked keys, in file order.
std::vector<std::pair<std::string, std::string>> golden_entries(const Maze& m,
                                                                const ForcedTable& t) {
    const ForcedTableStats& s = t.stats();
    char buf[64];
    std::vector<std::pair<std::string, std::string>> e;
    e.emplace_back("map", m.name());
    e.emplace_back("map_sha256", m.file_sha256());
    e.emplace_back("n", std::to_string(m.n()));
    e.emplace_back("solver", kForcedTableSolver);
    e.emplace_back("sweeps", std::to_string(t.sweeps()));
    e.emplace_back("prot_valid_ordered", std::to_string(s.valid_ordered));
    e.emplace_back("prot_forced", std::to_string(s.forced));
    std::snprintf(buf, sizeof buf, "%.6f", s.mean_T);
    e.emplace_back("prot_mean_T", buf);
    e.emplace_back("prot_median_T", std::to_string(s.median_T));
    e.emplace_back("prot_p90_T", std::to_string(s.p90_T));
    e.emplace_back("prot_max_T", std::to_string(s.max_T));
    e.emplace_back("table_sha256", t.hash());
    return e;
}

} // namespace

std::string forced_table_golden_text(const Maze& m, const ForcedTable& t) {
    std::ostringstream o;
    o << "# P5 forced-capture-time table (order b, k=2) golden values, written by pm_ptable.\n"
         "# Checked at every load (load_or_build_forced_table). prot_* are over protocol-R\n"
         "# valid ordered tuples (every ghost at BFS distance >= 8 from Pac-Man).\n";
    for (const auto& [k, v] : golden_entries(m, t))
        o << k << "=" << v << "\n";
    return o.str();
}

std::string check_forced_table_golden(const Maze& m, const ForcedTable& t,
                                      const std::string& path) {
    const std::string text = read_file(path);
    std::map<std::string, std::string> kv;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) return "malformed line: " + line;
        kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
    for (const auto& [k, v] : golden_entries(m, t)) {
        auto it = kv.find(k);
        if (it == kv.end()) return "missing key " + k;
        if (it->second != v) return k + ": golden " + it->second + ", built " + v;
    }
    return "";
}

std::string forced_table_golden_path(const std::string& golden_dir, const Maze& m) {
    return golden_dir + "/p5_" + m.name() + ".txt";
}

std::shared_ptr<const ForcedTable> load_or_build_forced_table(const Maze& m,
                                                              const std::string& golden_path,
                                                              bool write_golden_if_missing,
                                                              int threads) {
    auto t = std::make_shared<ForcedTable>(ForcedTable::build(m, threads));
    if (!std::filesystem::exists(golden_path)) {
        if (!write_golden_if_missing)
            throw std::runtime_error("P5 golden file missing: " + golden_path +
                                     " (run pm_ptable --map " + m.name() + " --build)");
        std::ofstream f(golden_path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot write " + golden_path);
        f << forced_table_golden_text(m, *t);
        if (!f) throw std::runtime_error("cannot write " + golden_path);
        return t;
    }
    const std::string err = check_forced_table_golden(m, *t, golden_path);
    if (!err.empty())
        throw std::runtime_error("P5 table does not match golden " + golden_path + ": " + err);
    return t;
}

} // namespace pm
