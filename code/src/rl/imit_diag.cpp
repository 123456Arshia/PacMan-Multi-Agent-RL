#include "imit_diag.hpp"

#include "exact/opponents.hpp"
#include "provenance.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <numbers>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace pm {

// ---------------------------------------------------------------------------------------------
// D1: collisions

namespace {

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}
inline uint64_t combine(uint64_t h, uint64_t v) { return mix64(h ^ (v + 0x9e3779b97f4a7c15ULL)); }

// Hash of `count` floats by their bit patterns (position dependent).
uint64_t hash_floats(const float* p, size_t count, uint64_t h) {
    for (size_t i = 0; i < count; i++) {
        uint32_t w;
        std::memcpy(&w, p + i, sizeof w);
        h = (h ^ w) * 0x100000001b3ULL;
        h ^= h >> 29;
    }
    return mix64(h);
}

int popcount16(uint16_t x) { return __builtin_popcount(x); }

// Marginal sets of a joint-action mask (bit j = a0 + 4 a1).
void marginals(uint16_t opt, uint16_t* m0, uint16_t* m1) {
    uint16_t a = 0, b = 0;
    for (int j = 0; j < 16; j++)
        if ((opt >> j) & 1) {
            a = static_cast<uint16_t>(a | (1u << (j & 3)));
            b = static_cast<uint16_t>(b | (1u << (j >> 2)));
        }
    *m0 = a;
    *m1 = b;
}

} // namespace

CollisionStats count_collisions(std::vector<KeyedSet>& items, int actions) {
    if (actions < 1 || actions > 16) throw std::invalid_argument("count_collisions: actions");
    std::sort(items.begin(), items.end(),
              [](const KeyedSet& a, const KeyedSet& b) { return a.key < b.key; });
    CollisionStats st;
    st.items = static_cast<int64_t>(items.size());
    size_t i = 0;
    while (i < items.size()) {
        size_t j = i;
        uint16_t inter = 0xffff, uni = 0;
        std::array<int64_t, 16> cnt{};
        bool same_sets = true;
        while (j < items.size() && items[j].key == items[i].key) {
            const uint16_t s = items[j].set;
            if (s == 0) throw std::invalid_argument("count_collisions: empty set");
            inter &= s;
            uni |= s;
            same_sets = same_sets && s == items[i].set;
            for (int a = 0; a < actions; a++)
                cnt[static_cast<size_t>(a)] += (s >> a) & 1;
            j++;
        }
        const int64_t size = static_cast<int64_t>(j - i);
        st.groups++;
        if (size > 1) {
            st.collision_groups++;
            st.collision_items += size;
        }
        if (inter == 0) {
            st.conflict_groups++;
            st.conflict_items += size;
            st.unavoidable += size - *std::max_element(cnt.begin(), cnt.end());
            // Two members with disjoint sets? Check the distinct sets of the group pairwise.
            std::vector<uint16_t> sets;
            for (size_t x = i; x < j; x++)
                sets.push_back(items[x].set);
            std::sort(sets.begin(), sets.end());
            sets.erase(std::unique(sets.begin(), sets.end()), sets.end());
            bool found = false;
            for (size_t x = 0; x < sets.size() && !found; x++)
                for (size_t y = x + 1; y < sets.size() && !found; y++)
                    found = (sets[x] & sets[y]) == 0;
            st.disjoint_pair_groups += found;
        }
        (void)uni;
        (void)same_sets;
        i = j;
    }
    return st;
}

uint64_t obs_input_hash(const Maze& m, const State& s, int slot, int H, bool dist_plane,
                        bool egocentric, bool with_time) {
    std::vector<float> planes(static_cast<size_t>(obs_plane_size(dist_plane)));
    float ctx[kObsCtx];
    encode(m, s, slot, H, planes.data(), ctx, dist_plane, egocentric);
    uint64_t h = hash_floats(planes.data(), planes.size(), 0x243f6a8885a308d3ULL);
    h = hash_floats(ctx, with_time ? kObsCtx : kObsCtx - 1, h);
    return h;
}

ObsKeyTable::ObsKeyTable(const Maze& m, int H, bool dist_plane, bool egocentric)
    : n_(m.n()), dist_(dist_plane) {
    const size_t n = static_cast<size_t>(n_);
    wall_.assign(n, 0);
    pos_.assign(n * n, 0);
    if (dist_) distp_.assign(n * n, 0);
    std::vector<float> planes(static_cast<size_t>(obs_plane_size(dist_plane)));
    float ctx[kObsCtx];
    for (int self = 0; self < n_; self++) {
        for (int x = 0; x < n_; x++) {
            State s;
            s.k = 2;
            s.pac = x;
            s.ghost[0] = self;
            s.ghost[1] = self;
            s.t = 0;
            encode(m, s, 0, H, planes.data(), ctx, dist_plane, egocentric);
            if (x == 0) wall_[static_cast<size_t>(self)] = hash_floats(planes.data(), kObsPlaneCells, 1);
            // Pac-Man's plane: exactly one 1.
            const float* pp = planes.data() + kObsPlaneCells;
            int at = -1, ones = 0;
            for (int i = 0; i < kObsPlaneCells; i++)
                if (pp[i] != 0.0f) {
                    at = i;
                    ones++;
                }
            if (ones != 1) throw std::logic_error("ObsKeyTable: Pac-Man plane is not one-hot");
            pos_[static_cast<size_t>(self) * n + static_cast<size_t>(x)] = static_cast<uint16_t>(at);
            if (dist_)
                distp_[static_cast<size_t>(x) * n + static_cast<size_t>(self)] =
                    hash_floats(planes.data() + 6 * kObsPlaneCells, kObsPlaneCells, 2);
        }
    }
}

uint64_t ObsKeyTable::key(int p, int self, int other, int slot) const {
    const size_t n = static_cast<size_t>(n_), sf = static_cast<size_t>(self);
    uint64_t h = wall_[sf];
    h = combine(h, pos_[sf * n + static_cast<size_t>(p)]);
    h = combine(h, pos_[sf * n + sf]);
    h = combine(h, pos_[sf * n + static_cast<size_t>(other)]);
    if (dist_) h = combine(h, distp_[static_cast<size_t>(p) * n + sf]);
    return combine(h, static_cast<uint64_t>(slot));
}

int ObsKeyTable::distinct_wall_planes() const {
    std::vector<uint64_t> w = wall_;
    std::sort(w.begin(), w.end());
    return static_cast<int>(std::unique(w.begin(), w.end()) - w.begin());
}

void LabelStructure::add(uint16_t optimal, uint16_t legal, bool same) {
    n++;
    sum_optimal += popcount16(optimal);
    sum_legal += popcount16(legal);
    uint16_t m0, m1;
    marginals(optimal, &m0, &m1);
    bool product = true;
    int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
    for (int a0 = 0; a0 < 4; a0++)
        for (int a1 = 0; a1 < 4; a1++) {
            const bool in = (optimal >> (a0 + 4 * a1)) & 1;
            if (((m0 >> a0) & 1) && ((m1 >> a1) & 1) && !in) product = false;
            c0[a0] += in;
            c1[a1] += in;
        }
    nonproduct += !product;
    const int b0 = *std::max_element(c0, c0 + 4), b1 = *std::max_element(c1, c1 + 4);
    int lo0 = -1, lo1 = -1;
    bool any_bad = false;
    for (int a0 = 0; a0 < 4; a0++) {
        if (c0[a0] != b0) continue;
        if (lo0 < 0) lo0 = a0;
        for (int a1 = 0; a1 < 4; a1++) {
            if (c1[a1] != b1) continue;
            if (lo1 < 0) lo1 = a1;
            if (!((optimal >> (a0 + 4 * a1)) & 1)) any_bad = true;
        }
    }
    marg_invalid_low += !((optimal >> (lo0 + 4 * lo1)) & 1);
    marg_invalid_any += any_bad;
    if (same) {
        same_cell++;
        bool diag = false;
        for (int a = 0; a < 4; a++)
            diag = diag || ((optimal >> (a + 4 * a)) & 1);
        same_cell_nodiag += !diag;
    }
}

namespace {

void merge(LabelStructure& a, const LabelStructure& b) {
    a.n += b.n;
    a.nonproduct += b.nonproduct;
    a.marg_invalid_low += b.marg_invalid_low;
    a.marg_invalid_any += b.marg_invalid_any;
    a.same_cell += b.same_cell;
    a.same_cell_nodiag += b.same_cell_nodiag;
    a.sum_optimal += b.sum_optimal;
    a.sum_legal += b.sum_legal;
}

} // namespace

ObsDiagMap obs_diag_map(const OracleContext& c, int H, int threads,
                        const OracleDataset* labelled) {
    const Maze& m = c.m;
    const int n = m.n();
    const size_t N = static_cast<size_t>(n);
    ObsDiagMap out;
    out.map = m.name();
    out.n = n;
    out.wraps = m.wraps();
    const int nt = std::max(1, threads);

    // A*(s) of every ordered non-terminal state with finite T (0 = not such a state).
    std::vector<uint16_t> opt(N * N * N, 0);
    std::vector<LabelStructure> part(static_cast<size_t>(n));
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (int p = 0; p < n; p++) {
        LabelStructure ls;
        for (int a = 0; a < n; a++) {
            if (a == p) continue;
            for (int b = 0; b < n; b++) {
                if (b == p || c.t.at(p, a, b) == SimTable::kNotForced) continue;
                State s;
                s.k = 2;
                s.pac = p;
                s.ghost[0] = a;
                s.ghost[1] = b;
                s.t = 0;
                const JointEval e = c.eval(s);
                opt[c.t.index(p, a, b)] = e.optimal;
                ls.add(e.optimal, e.legal, a == b);
            }
        }
        part[static_cast<size_t>(p)] = ls;
    }
    for (const LabelStructure& ls : part)
        merge(out.all, ls);

    if (labelled)
        for (const OracleSample& o : labelled->samples)
            (o.kind == 0 ? out.traj : out.unif).add(o.optimal, o.legal, o.g0 == o.g1);

    std::vector<std::unique_ptr<ObsKeyTable>> keys;
    for (const ObsVariant& v : kObsVariants)
        keys.push_back(std::make_unique<ObsKeyTable>(m, H, v.dist_plane, v.egocentric));
    for (int v = 0; v < 3; v++) {
        out.view[v].distinct_wall_planes = keys[static_cast<size_t>(v)]->distinct_wall_planes();
        out.wall_hashes[v] = keys[static_cast<size_t>(v)]->wall_hashes();
    }
    // 9 counts: (view, joint | ghost 0 | ghost 1).
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
    for (int task = 0; task < 9; task++) {
        const int v = task / 3, which = task % 3;
        const ObsKeyTable& kt = *keys[static_cast<size_t>(v)];
        std::vector<KeyedSet> items;
        items.reserve(static_cast<size_t>(out.all.n));
        for (int p = 0; p < n; p++)
            for (int a = 0; a < n; a++)
                for (int b = 0; b < n; b++) {
                    const uint16_t o = opt[c.t.index(p, a, b)];
                    if (!o) continue;
                    uint16_t m0, m1;
                    marginals(o, &m0, &m1);
                    if (which == 0)
                        items.push_back(
                            KeyedSet{combine(kt.key(p, a, b, 0), kt.key(p, b, a, 1)), o});
                    else if (which == 1)
                        items.push_back(KeyedSet{kt.key(p, a, b, 0), m0});
                    else
                        items.push_back(KeyedSet{kt.key(p, b, a, 1), m1});
                }
        const CollisionStats st = count_collisions(items, which == 0 ? 16 : 4);
        if (which == 0)
            out.view[v].joint = st;
        else
            out.view[v].ghost[which - 1] = st;
    }
    return out;
}

namespace {

void write_label_structure(std::ostream& f, const LabelStructure& s) {
    f << ',' << s.n << ',' << s.nonproduct << ',' << s.marg_invalid_low << ','
      << s.marg_invalid_any << ',' << s.same_cell << ',' << s.same_cell_nodiag << ','
      << s.sum_optimal << ',' << s.sum_legal;
}

void write_collision_row(std::ostream& f, const std::string& scope, const char* view,
                         const char* target, const CollisionStats& s, int wall_planes) {
    f << scope << ',' << view << ',' << target << ',' << s.items << ',' << s.groups << ','
      << s.collision_groups << ',' << s.collision_items << ',' << s.conflict_groups << ','
      << s.conflict_items << ',' << s.disjoint_pair_groups << ',' << s.unavoidable << ','
      << wall_planes << '\n';
}

void add_stats(CollisionStats& a, const CollisionStats& b) {
    a.items += b.items;
    a.groups += b.groups;
    a.collision_groups += b.collision_groups;
    a.collision_items += b.collision_items;
    a.conflict_groups += b.conflict_groups;
    a.conflict_items += b.conflict_items;
    a.disjoint_pair_groups += b.disjoint_pair_groups;
    a.unavoidable += b.unavoidable;
}

} // namespace

int run_obs_diag(const ObsDiagConfig& cfg, const std::string& root) {
    std::filesystem::create_directories(cfg.out_dir);
    const EvaderSet lab = parse_evader_set(cfg.labels);
    const std::vector<std::string> maps = read_map_list(cfg.maps, root);
    std::ofstream fm(cfg.out_dir + "/obs_maps.csv");
    fm << "map,n,wraps";
    for (const char* pre : {"all", "traj", "unif"})
        for (const char* col : {"n", "nonproduct", "marg_invalid_low", "marg_invalid_any",
                                "same_cell", "same_cell_nodiag", "sum_optimal", "sum_legal"})
            fm << ',' << pre << '_' << col;
    fm << ",seconds\n";
    std::ofstream fc(cfg.out_dir + "/obs_collisions.csv");
    fc << "scope,obs,target,items,groups,collision_groups,collision_items,conflict_groups,"
          "conflict_items,disjoint_pair_groups,unavoidable,distinct_wall_planes\n";
    std::ofstream chk(cfg.out_dir + "/obs_check.txt");

    // Pooled over maps. Enumerated states: per-map counts summed, which is the pooled count iff
    // no encoded wall plane is shared between two maps (checked below). Labelled states: the
    // exact-input hashes of all maps in one count.
    CollisionStats sum[3][3];
    std::vector<KeyedSet> real[3][3];
    std::map<uint64_t, std::string> wall_owner[3];
    int64_t shared_wall_planes[3] = {0, 0, 0};
    int failed = 0;
    for (const std::string& mp : maps) {
        const auto t0 = std::chrono::steady_clock::now();
        const Maze m = Maze::load(mp);
        std::shared_ptr<const ForcedTable> w;
        if (lab == EvaderSet::P5)
            w = load_or_build_forced_table(m, forced_table_golden_path(cfg.golden_dir, m), false,
                                           cfg.threads);
        const SimTable table = load_or_build_sim_table(m, lab, cfg.tables, w.get(), cfg.threads);
        const OracleContext ctx{m, table, w};
        std::optional<OracleDataset> data;
        if (!cfg.data_dir.empty()) {
            data = OracleDataset::load(imit_dataset_path(cfg.data_dir, m.name(), cfg.labels));
            if (data->map_sha256 != m.file_sha256())
                throw std::runtime_error("state set of another map: " + m.name());
        }
        const ObsDiagMap d = obs_diag_map(ctx, cfg.H, cfg.threads, data ? &*data : nullptr);
        fm << d.map << ',' << d.n << ',' << (d.wraps ? 1 : 0);
        write_label_structure(fm, d.all);
        write_label_structure(fm, d.traj);
        write_label_structure(fm, d.unif);
        for (int v = 0; v < 3; v++) {
            const char* vn = kObsVariants[v].name;
            write_collision_row(fc, d.map, vn, "joint", d.view[v].joint,
                                d.view[v].distinct_wall_planes);
            write_collision_row(fc, d.map, vn, "ghost0", d.view[v].ghost[0],
                                d.view[v].distinct_wall_planes);
            write_collision_row(fc, d.map, vn, "ghost1", d.view[v].ghost[1],
                                d.view[v].distinct_wall_planes);
            add_stats(sum[v][0], d.view[v].joint);
            add_stats(sum[v][1], d.view[v].ghost[0]);
            add_stats(sum[v][2], d.view[v].ghost[1]);
            std::set<uint64_t> mine(d.wall_hashes[v].begin(), d.wall_hashes[v].end());
            for (uint64_t h : mine) {
                auto [it, fresh] = wall_owner[v].emplace(h, d.map);
                if (!fresh) shared_wall_planes[v]++;
            }
        }
        // The labelled states (distinct positions): exact-input hashes, and the consistency of
        // ObsKeyTable with them (equal keys <=> equal hashes).
        if (data) {
            std::set<std::array<int, 3>> seen;
            for (int v = 0; v < 3; v++) {
                const ObsVariant& ov = kObsVariants[v];
                const ObsKeyTable kt(m, cfg.H, ov.dist_plane, ov.egocentric);
                std::unordered_map<uint64_t, uint64_t> h2k, k2h;
                seen.clear();
                int64_t bad = 0, checked = 0;
                for (const OracleSample& o : data->samples) {
                    if (!seen.insert({o.p, o.g0, o.g1}).second) continue;
                    State s;
                    s.k = 2;
                    s.pac = o.p;
                    s.ghost[0] = o.g0;
                    s.ghost[1] = o.g1;
                    s.t = o.t;
                    uint64_t h[2];
                    for (int slot = 0; slot < 2; slot++) {
                        h[slot] = obs_input_hash(m, s, slot, cfg.H, ov.dist_plane, ov.egocentric);
                        const uint64_t k =
                            kt.key(o.p, slot == 0 ? o.g0 : o.g1, slot == 0 ? o.g1 : o.g0, slot);
                        auto a = h2k.emplace(h[slot], k);
                        auto b = k2h.emplace(k, h[slot]);
                        bad += a.first->second != k || b.first->second != h[slot];
                        checked++;
                    }
                    uint16_t m0, m1;
                    marginals(o.optimal, &m0, &m1);
                    real[v][0].push_back(KeyedSet{combine(h[0], h[1]), o.optimal});
                    real[v][1].push_back(KeyedSet{h[0], m0});
                    real[v][2].push_back(KeyedSet{h[1], m1});
                }
                chk << d.map << ' ' << ov.name << ": " << checked
                    << " inputs of distinct labelled states, key/hash mismatches " << bad << '\n';
                failed += bad != 0;
            }
        }
        const double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fm << ',' << sec << '\n';
        fm.flush();
        fc.flush();
        std::fprintf(stderr, "obsdiag %s: n %d, %lld states (%.1fs)\n", d.map.c_str(), d.n,
                     static_cast<long long>(d.all.n), sec);
    }
    const char* targets[3] = {"joint", "ghost0", "ghost1"};
    for (int v = 0; v < 3; v++) {
        for (int w = 0; w < 3; w++)
            write_collision_row(fc, "ALL-enumerated", kObsVariants[v].name, targets[w], sum[v][w],
                                static_cast<int>(wall_owner[v].size()));
        for (int w = 0; w < 3; w++) {
            const CollisionStats st = count_collisions(real[v][w], w == 0 ? 16 : 4);
            write_collision_row(fc, "ALL-labelled-exact-hash", kObsVariants[v].name, targets[w],
                                st, 0);
        }
        chk << "wall planes shared between two maps, " << kObsVariants[v].name << ": "
            << shared_wall_planes[v] << '\n';
    }
    chk << "failed_checks " << failed << '\n';
    return failed;
}

// ---------------------------------------------------------------------------------------------
// D3: DAgger

DaggerConfig dagger_config_from(const KeyValues& kv) {
    DaggerConfig c;
    for (const auto& [k, v] : kv) {
        if (k == "head") c.head = v;
        else if (k == "obs") c.obs = v;
        else if (k == "arch") c.arch = v;
        else if (k == "width") c.width = std::stoi(v);
        else if (k == "fc") c.fc = std::stoi(v);
        else if (k == "labels") c.labels = v;
        else if (k == "seed") c.seed = std::stoull(v);
        else if (k == "rounds") c.rounds = std::stoi(v);
        else if (k == "epochs0") c.epochs0 = std::stoi(v);
        else if (k == "lr") c.lr = std::stod(v);
        else if (k == "lr_final") c.lr_final = std::stod(v);
        else if (k == "round_epochs") c.round_epochs = std::stoi(v);
        else if (k == "round_lr") c.round_lr = std::stod(v);
        else if (k == "round_lr_final") c.round_lr_final = std::stod(v);
        else if (k == "batch") c.batch = std::stoi(v);
        else if (k == "threads") c.threads = std::stoi(v);
        else if (k == "H") c.H = std::stoi(v);
        else if (k == "starts_per_round") c.starts_per_round = std::stoi(v);
        else if (k == "eval_limit") c.eval_limit = std::stoi(v);
        else if (k == "eval_seed") c.eval_seed = std::stoull(v);
        else if (k == "train_set") c.train_set = v;
        else if (k == "data_dir") c.data_dir = v;
        else if (k == "tables") c.tables = v;
        else if (k == "out_dir") c.out_dir = v;
        else if (k == "golden_dir") c.golden_dir = v;
        else if (k == "init") c.init = v;
        else if (k == "resume") c.resume = std::stoi(v) != 0;
        else if (k == "exclude_heldout") c.exclude_heldout = std::stoi(v) != 0;
        else if (k == "control_of") c.control_of = v;
        else if (k == "control_wait") c.control_wait = std::stoi(v);
        else if (k == "stop_after") c.stop_after = std::stoi(v);
        else throw std::invalid_argument("unknown key '" + k + "'");
    }
    parse_imit_head(c.head);
    bool d = false, e = false;
    parse_imit_obs(c.obs, &d, &e);
    parse_evader_set(c.labels);
    if (c.rounds < 0 || c.epochs0 < 0 || c.round_epochs < 0 || c.batch < 1 || !(c.lr > 0) ||
        !(c.lr_final > 0) || !(c.round_lr > 0) || !(c.round_lr_final > 0) || c.H < 1 ||
        c.H > 256 || c.starts_per_round < 1 || c.eval_limit < 0 || c.control_wait < 0)
        throw std::invalid_argument("dagger config: bad value");
    if (c.train_set.empty() || c.data_dir.empty() || c.tables.empty() || c.out_dir.empty())
        throw std::invalid_argument(
            "dagger config: train_set, data_dir, tables and out_dir are required");
    return c;
}

std::string dagger_config_text(const DaggerConfig& c) {
    std::ostringstream o;
    o << "head=" << c.head << "\nobs=" << c.obs << "\narch=" << c.arch << "\nwidth=" << c.width
      << "\nfc=" << c.fc << "\nlabels=" << c.labels << "\nseed=" << c.seed
      << "\nrounds=" << c.rounds << "\nepochs0=" << c.epochs0 << "\nlr=" << c.lr
      << "\nlr_final=" << c.lr_final << "\nround_epochs=" << c.round_epochs
      << "\nround_lr=" << c.round_lr << "\nround_lr_final=" << c.round_lr_final
      << "\nbatch=" << c.batch << "\nthreads=" << c.threads << "\nH=" << c.H
      << "\nstarts_per_round=" << c.starts_per_round << "\neval_limit=" << c.eval_limit
      << "\neval_seed=" << c.eval_seed << "\ntrain_set=" << c.train_set
      << "\ndata_dir=" << c.data_dir << "\ntables=" << c.tables << "\nout_dir=" << c.out_dir
      << "\ninit=" << c.init << "\n";
    // Opt-in keys: listed only when set, so the text of a default run is unchanged.
    if (c.resume) o << "resume=1\n";
    if (c.exclude_heldout) o << "exclude_heldout=1\n";
    if (!c.control_of.empty())
        o << "control_of=" << c.control_of << "\ncontrol_wait=" << c.control_wait << "\n";
    return o.str();
}

namespace {

struct DRef {
    int map;
    const OracleSample* o;
};

State dstate(const OracleSample& o, int t) {
    State s;
    s.k = 2;
    s.pac = o.p;
    s.ghost[0] = o.g0;
    s.ghost[1] = o.g1;
    s.t = t;
    return s;
}

torch::Tensor dmask(const std::vector<const OracleSample*>& ss) {
    auto t = torch::empty({static_cast<int64_t>(ss.size()), 16}, torch::kBool);
    bool* p = t.data_ptr<bool>();
    for (size_t b = 0; b < ss.size(); b++)
        for (int j = 0; j < 16; j++)
            p[b * 16 + static_cast<size_t>(j)] = (ss[b]->optimal >> j) & 1;
    return t;
}

double cosine(double hi, double lo, int e, int epochs) {
    if (epochs <= 1) return hi;
    const double x = static_cast<double>(e - 1) / static_cast<double>(epochs - 1);
    return lo + 0.5 * (hi - lo) * (1.0 + std::cos(std::numbers::pi * x));
}

std::string f6(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

std::array<int, 3> pkey(int p, int a, int b) {
    if (a > b) std::swap(a, b);
    return {p, a, b};
}

// The config text without the keys that may change between a run and its resume.
std::string resume_config(const DaggerConfig& cfg) {
    std::istringstream in(dagger_config_text(cfg));
    std::string line, out;
    while (std::getline(in, line))
        if (line.rfind("rounds=", 0) != 0 && line.rfind("control_wait=", 0) != 0)
            out += line + ";";
    return out;
}

std::string g17(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

// What one collection did (kept with the states, so a resumed round can log it).
struct CollectStats {
    int64_t new_states = 0;
    int episodes = 0;
    double capture_rate = 0.0, valid_rate = 0.0;
    int64_t skipped_heldout = 0, skipped_bench = 0;
};
struct DState {
    int map, p, g0, g1, t;
};

const char* kDaggerStatesMagic = "pm-dagger-states-v1";

void save_dagger_states(const std::string& path, const std::vector<CollectStats>& stats,
                        const std::vector<DState>& states) {
    std::ofstream f(path + ".tmp");
    f << kDaggerStatesMagic << "\n";
    size_t at = 0;
    for (size_t r = 0; r < stats.size(); r++) {
        const CollectStats& c = stats[r];
        f << "round " << r + 1 << ' ' << c.new_states << ' ' << c.episodes << ' '
          << g17(c.capture_rate) << ' ' << g17(c.valid_rate) << ' ' << c.skipped_heldout << ' '
          << c.skipped_bench << "\n";
        for (int64_t k = 0; k < c.new_states; k++, at++) {
            const DState& d = states[at];
            f << d.map << ' ' << d.p << ' ' << d.g0 << ' ' << d.g1 << ' ' << d.t << "\n";
        }
    }
    f << "end\n";
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
    sync_rename(path + ".tmp", path);
}

// Reads at most `max_rounds` rounds. A missing file gives nothing.
void load_dagger_states(const std::string& path, size_t max_rounds,
                        std::vector<CollectStats>* stats, std::vector<DState>* states) {
    std::ifstream f(path);
    if (!f) return;
    std::string word;
    f >> word;
    if (word != kDaggerStatesMagic) throw std::runtime_error(path + ": unknown format");
    while (f >> word && word == "round" && stats->size() < max_rounds) {
        size_t r = 0;
        CollectStats c;
        f >> r >> c.new_states >> c.episodes >> c.capture_rate >> c.valid_rate >>
            c.skipped_heldout >> c.skipped_bench;
        if (!f || r != stats->size() + 1) throw std::runtime_error(path + ": bad round header");
        for (int64_t k = 0; k < c.new_states; k++) {
            DState d{};
            f >> d.map >> d.p >> d.g0 >> d.g1 >> d.t;
            states->push_back(d);
        }
        if (!f) throw std::runtime_error(path + ": truncated");
        stats->push_back(c);
    }
}

std::vector<std::string> csv_cells(const std::string& line) {
    std::vector<std::string> c;
    std::istringstream ls(line);
    std::string cell;
    while (std::getline(ls, cell, ','))
        c.push_back(cell);
    return c;
}

DaggerRoundRow parse_round_row(const std::string& line) {
    const std::vector<std::string> c = csv_cells(line);
    if (c.size() < 16) throw std::runtime_error("dagger_log.csv: bad row: " + line);
    DaggerRoundRow r;
    r.round = std::stoi(c[0]);
    r.epochs = std::stoi(c[1]);
    r.new_states = std::stoll(c[2]);
    r.agg_states = std::stoll(c[3]);
    r.train_loss = std::stod(c[4]);
    r.trained_valid = std::stod(c[5]);
    r.heldout_valid = std::stod(c[6]);
    r.dagger_valid = std::stod(c[7]);
    r.collect_episodes = std::stoi(c[8]);
    r.collect_capture_rate = std::stod(c[9]);
    r.collect_valid_rate = std::stod(c[10]);
    r.bench_episodes = std::stoi(c[11]);
    r.bench_capture_rate = std::stod(c[12]);
    r.bench_forced = std::stoll(c[13]);
    r.bench_valid_rate = std::stod(c[14]);
    r.seconds = std::stod(c[15]);
    if (c.size() >= 20) {
        r.steps = std::stoll(c[16]);
        r.samples = std::stoll(c[17]);
        r.skipped_heldout = std::stoll(c[18]);
        r.skipped_bench = std::stoll(c[19]);
    }
    return r;
}

// agg_states of round `round` of the reference run; -1 if it is not known (yet). Read from the
// reference's dagger_states.txt (written right after the collection of the round, so the control
// does not have to wait for the reference's training) or, if the reference keeps no such file,
// from the complete rows of its dagger_log.csv.
int64_t reference_agg_states(const std::string& dir, int round) {
    if (std::ifstream sf(dir + "/dagger_states.txt"); sf) {
        std::string line;
        int64_t agg = 0;
        while (std::getline(sf, line)) {
            if (line.rfind("round ", 0) != 0) continue;
            std::istringstream ls(line.substr(6));
            int r = 0;
            int64_t n = 0;
            ls >> r >> n;
            agg += n;
            if (r == round) return agg;
        }
        return -1;
    }
    std::ifstream f(dir + "/dagger_log.csv");
    std::string line;
    if (!f || !std::getline(f, line)) return -1;
    while (std::getline(f, line)) {
        if (f.eof()) break; // no newline yet: a partial row
        const std::vector<std::string> c = csv_cells(line);
        if (c.size() >= 16 && std::stoi(c[0]) == round) return std::stoll(c[3]);
    }
    return -1;
}

} // namespace

DaggerResult run_dagger(const DaggerConfig& cfg, const std::string& root, bool verbose) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    std::filesystem::create_directories(cfg.out_dir);
    const EvaderSet lab = parse_evader_set(cfg.labels);
    const std::string golden = cfg.golden_dir.empty() ? root + "/configs" : cfg.golden_dir;
    const bool control = !cfg.control_of.empty();
    const bool ext = cfg.resume || cfg.exclude_heldout || control; // the opt-in columns

    // Maps: labelled state sets, tables, benchmark starts, P5.
    const std::vector<ImitMapData> train =
        load_imit_maps(cfg.train_set, cfg.data_dir, cfg.labels, cfg.H, root);
    const std::vector<ValSetLine> lines = load_val_set(resolve_path(cfg.train_set, root), root);
    if (lines.size() != train.size()) throw std::runtime_error("dagger: train_set must be a set file");
    struct MapCtx {
        std::shared_ptr<const ForcedTable> w;
        std::unique_ptr<SimTable> table;
        std::unique_ptr<OracleContext> ctx;
        std::unique_ptr<PacmanPolicy> pac;
        std::unique_ptr<StartSet> bench;
        std::set<std::array<int, 3>> excluded; // benchmark starts
        std::set<std::array<int, 3>> heldout;  // novel held-out states (exclude_heldout)
        std::deque<OracleSample> dagger; // aggregated DAgger states (stable addresses)
    };
    std::vector<MapCtx> mc(train.size());
    for (size_t i = 0; i < train.size(); i++) {
        const Maze& m = train[i].maze;
        MapCtx& c = mc[i];
        c.w = load_or_build_forced_table(m, forced_table_golden_path(golden, m), false,
                                         cfg.threads);
        c.table = std::make_unique<SimTable>(
            load_or_build_sim_table(m, lab, cfg.tables, c.w.get(), cfg.threads));
        c.ctx = std::make_unique<OracleContext>(OracleContext{m, *c.table, c.w});
        c.pac = make_pacman("P5", m, c.w);
        c.bench = std::make_unique<StartSet>(StartSet::load(lines[i].starts, m));
        for (const State& s : c.bench->starts)
            c.excluded.insert(pkey(s.pac, s.ghost[0], s.ghost[1]));
        if (cfg.exclude_heldout)
            for (const OracleSample& o : train[i].data.samples)
                if (o.heldout == kHeldout) c.heldout.insert(pkey(o.p, o.g0, o.g1));
    }

    // Model.
    std::unique_ptr<ImitModel> owned;
    if (!cfg.init.empty()) {
        owned = ImitModel::load(cfg.init, cfg.H, cfg.threads);
    } else {
        ImitModelConfig c;
        c.head = parse_imit_head(cfg.head);
        parse_imit_obs(cfg.obs, &c.obs_dist_plane, &c.obs_egocentric);
        c.H = cfg.H;
        c.seed = cfg.seed;
        c.threads = cfg.threads;
        c.arch = cfg.arch;
        c.width = cfg.width;
        c.fc = cfg.fc;
        owned = std::make_unique<ImitModel>(c);
    }
    ImitEvalPolicy policy(std::move(owned), "dagger", "-");
    ImitModel& model = policy.model();
    const ImitModelConfig mcfg = model.config();
    torch::optim::Adam opt(model.parameters(), torch::optim::AdamOptions(cfg.lr));

    std::vector<DRef> base_refs, heldout_refs, dagger_refs;
    for (size_t i = 0; i < train.size(); i++)
        for (const OracleSample& o : train[i].data.samples) {
            if (o.heldout == 0) base_refs.push_back(DRef{static_cast<int>(i), &o});
            if (o.heldout == kHeldout) heldout_refs.push_back(DRef{static_cast<int>(i), &o});
        }
    if (base_refs.empty()) throw std::runtime_error("dagger: no training states");

    DaggerResult res;
    res.parameters = model.num_parameters();
    if (verbose)
        std::fprintf(stderr, "dagger %s/%s arch %s w%d fc%d seed %llu: %zu maps, %zu trained "
                             "states, %lld parameters\n",
                     imit_head_name(mcfg.head),
                     imit_obs_name(mcfg.obs_dist_plane, mcfg.obs_egocentric).c_str(),
                     mcfg.arch.c_str(), mcfg.width, mcfg.fc,
                     static_cast<unsigned long long>(cfg.seed), train.size(), base_refs.size(),
                     static_cast<long long>(res.parameters));

    auto valid_rate = [&](const std::vector<DRef>& refs) {
        if (refs.empty()) return 0.0;
        torch::NoGradGuard ng;
        const size_t B = 1024;
        int64_t valid = 0;
        std::vector<ImitItem> items;
        for (size_t from = 0; from < refs.size(); from += B) {
            const size_t cnt = std::min(B, refs.size() - from);
            items.clear();
            for (size_t b = 0; b < cnt; b++) {
                const DRef& r = refs[from + b];
                items.push_back(ImitItem{&train[static_cast<size_t>(r.map)].maze,
                                         dstate(*r.o, r.o->t)});
            }
            const ObsBatch ob = encode_items(items.data(), static_cast<int64_t>(cnt), cfg.H,
                                             mcfg.obs_dist_plane, mcfg.obs_egocentric, cfg.threads);
            const std::vector<int> g = model.greedy(ob, static_cast<int64_t>(cnt));
            for (size_t b = 0; b < cnt; b++)
                valid += (refs[from + b].o->optimal >> g[b]) & 1;
        }
        return static_cast<double>(valid) / static_cast<double>(refs.size());
    };

    auto set_lr = [&](double lr) {
        for (auto& g : opt.param_groups())
            static_cast<torch::optim::AdamOptions&>(g.options()).lr(lr);
    };
    // One gradient step on items / part; returns the batch's mean loss.
    std::vector<ImitItem> items;
    std::vector<const OracleSample*> part;
    auto train_batch = [&] {
        const int64_t cnt = static_cast<int64_t>(items.size());
        const ObsBatch ob = encode_items(items.data(), cnt, cfg.H, mcfg.obs_dist_plane,
                                         mcfg.obs_egocentric, cfg.threads);
        opt.zero_grad();
        const auto loss = imit_set_nll(model.joint_logp(ob, cnt), dmask(part)).mean();
        loss.backward();
        opt.step();
        return loss.item<double>();
    };

    int global_epoch = 0;
    // One epoch over base + DAgger states; returns the mean loss.
    auto train_epoch = [&](double lr, DaggerRoundRow& row) {
        global_epoch++;
        set_lr(lr);
        std::vector<DRef> refs = base_refs;
        refs.insert(refs.end(), dagger_refs.begin(), dagger_refs.end());
        std::vector<size_t> order(refs.size());
        for (size_t i = 0; i < order.size(); i++)
            order[i] = i;
        Stream sh(stream_key("imitdiag-dagger-shuffle", cfg.seed, static_cast<uint64_t>(global_epoch)));
        for (size_t i = order.size(); i > 1; i--)
            std::swap(order[i - 1], order[static_cast<size_t>(sh.uniform(i))]);
        Stream ts(stream_key("imitdiag-dagger-t", cfg.seed, static_cast<uint64_t>(global_epoch)));
        double loss_sum = 0.0;
        for (size_t from = 0; from < order.size(); from += static_cast<size_t>(cfg.batch)) {
            const size_t cnt = std::min(static_cast<size_t>(cfg.batch), order.size() - from);
            items.clear();
            part.clear();
            for (size_t b = 0; b < cnt; b++) {
                const DRef& r = refs[order[from + b]];
                const int t = static_cast<int>(ts.uniform(static_cast<uint64_t>(cfg.H)));
                items.push_back(ImitItem{&train[static_cast<size_t>(r.map)].maze, dstate(*r.o, t)});
                part.push_back(r.o);
            }
            loss_sum += train_batch() * static_cast<double>(cnt);
            row.steps++;
        }
        row.samples += static_cast<int64_t>(order.size());
        return loss_sum / static_cast<double>(order.size());
    };

    // Control runs (control_of): passes over the original states that go on across chunks and
    // rounds. ctl_pass is the 1-based pass in progress (0: none yet), ctl_pos the next batch in it.
    int ctl_pass = 0;
    size_t ctl_pos = 0;
    std::vector<size_t> ctl_order;
    std::vector<int> ctl_t;
    auto ctl_load_pass = [&] {
        ctl_order.resize(base_refs.size());
        for (size_t i = 0; i < ctl_order.size(); i++)
            ctl_order[i] = i;
        Stream sh(stream_key("imitm1-control-shuffle", cfg.seed, static_cast<uint64_t>(ctl_pass)));
        for (size_t i = ctl_order.size(); i > 1; i--)
            std::swap(ctl_order[i - 1], ctl_order[static_cast<size_t>(sh.uniform(i))]);
        Stream ts(stream_key("imitm1-control-t", cfg.seed, static_cast<uint64_t>(ctl_pass)));
        ctl_t.resize(base_refs.size());
        for (int& t : ctl_t)
            t = static_cast<int>(ts.uniform(static_cast<uint64_t>(cfg.H)));
    };
    // `steps` gradient steps on the original states; returns the mean loss.
    auto control_chunk = [&](double lr, int64_t steps, DaggerRoundRow& row) {
        global_epoch++;
        set_lr(lr);
        double loss_sum = 0.0;
        int64_t n = 0;
        const size_t B = static_cast<size_t>(cfg.batch);
        for (int64_t k = 0; k < steps; k++) {
            if (ctl_pass == 0 || ctl_pos * B >= base_refs.size()) {
                ctl_pass++;
                ctl_pos = 0;
                ctl_load_pass();
            }
            const size_t from = ctl_pos * B;
            const size_t cnt = std::min(B, base_refs.size() - from);
            items.clear();
            part.clear();
            for (size_t b = 0; b < cnt; b++) {
                const DRef& r = base_refs[ctl_order[from + b]];
                items.push_back(ImitItem{&train[static_cast<size_t>(r.map)].maze,
                                         dstate(*r.o, ctl_t[from + b])});
                part.push_back(r.o);
            }
            loss_sum += train_batch() * static_cast<double>(cnt);
            n += static_cast<int64_t>(cnt);
            ctl_pos++;
            row.steps++;
        }
        row.samples += n;
        return n ? loss_sum / static_cast<double>(n) : 0.0;
    };

    std::vector<CollectStats> collected; // collected[r - 1]: the collection of round r
    std::vector<DState> dstates;         // every aggregated state, in collection order
    auto add_state = [&](const DState& d) {
        MapCtx& c = mc[static_cast<size_t>(d.map)];
        State s;
        s.k = 2;
        s.pac = d.p;
        s.ghost[0] = d.g0;
        s.ghost[1] = d.g1;
        s.t = d.t;
        c.dagger.push_back(make_oracle_sample(*c.ctx, s, 0, false, s.t));
        dagger_refs.push_back(DRef{d.map, &c.dagger.back()});
    };

    // Rolls the current policy out from fresh starts and aggregates the visited forced states.
    auto collect = [&](int round) {
        CollectStats st;
        int64_t forced = 0, valid = 0;
        int captures = 0, episodes = 0;
        for (size_t i = 0; i < train.size(); i++) {
            const Maze& m = train[i].maze;
            MapCtx& c = mc[i];
            for (int j = 0; j < cfg.starts_per_round; j++) {
                const uint64_t id = static_cast<uint64_t>(round) * 1000000ULL + static_cast<uint64_t>(j);
                Stream ss(stream_key("imitdiag-dagger-start-" + m.name(), cfg.seed, id));
                State s;
                long tries = 0;
                do {
                    if (++tries > 1000000)
                        throw std::runtime_error("dagger: no forced start on " + m.name());
                    s = sample_start(m, 2, ss);
                } while (c.excluded.count(pkey(s.pac, s.ghost[0], s.ghost[1])) ||
                         c.table->at(s) == SimTable::kNotForced);
                s.t = 0;
                Stream env(stream_key("imitdiag-dagger-env-" + m.name(), cfg.seed, id));
                episodes++;
                while (true) {
                    const int pa = c.pac->act(m, s, env);
                    int ga[2];
                    policy.act(m, s, 0.0, env, ga, nullptr);
                    if (c.table->at(s) != SimTable::kNotForced) {
                        const OracleSample o = make_oracle_sample(*c.ctx, s, 0, false, s.t);
                        forced++;
                        valid += (o.optimal >> (ga[0] + 4 * ga[1])) & 1;
                        const std::array<int, 3> key = pkey(s.pac, s.ghost[0], s.ghost[1]);
                        if (cfg.exclude_heldout && c.excluded.count(key)) {
                            st.skipped_bench++;
                        } else if (cfg.exclude_heldout && c.heldout.count(key)) {
                            st.skipped_heldout++;
                        } else {
                            const DState d{static_cast<int>(i), s.pac, s.ghost[0], s.ghost[1], s.t};
                            dstates.push_back(d);
                            add_state(d);
                            st.new_states++;
                        }
                    }
                    const StepResult sr = step(m, s, pa, ga, cfg.H);
                    s = sr.next;
                    if (sr.done) {
                        captures += sr.captured;
                        break;
                    }
                }
            }
        }
        st.episodes = episodes;
        st.capture_rate = episodes ? static_cast<double>(captures) / episodes : 0.0;
        st.valid_rate = forced ? static_cast<double>(valid) / static_cast<double>(forced) : 0.0;
        return st;
    };

    // Opt-in resume: the state after the last finished epoch.
    const std::string ckpt_path = cfg.out_dir + "/ckpt.pt";
    const std::string states_path = cfg.out_dir + "/dagger_states.txt";
    const std::string log_path = cfg.out_dir + "/dagger_log.csv";
    const std::string bench_path = cfg.out_dir + "/dagger_bench.csv";
    int r0 = 0, e0 = 0, resumes = 0;
    double elapsed_before = 0.0, round_before = 0.0;
    DaggerRoundRow partial; // the round in progress at the checkpoint
    std::string meta;
    bool fell_back = false;
    const bool resumed =
        cfg.resume && load_imit_checkpoint(ckpt_path, model, opt, &meta, &fell_back);
    if (cfg.resume && !resumed) imit_clear_resumes(cfg.out_dir);
    if (resumed) {
        if (imit_meta_get(meta, "config") != resume_config(cfg))
            throw std::runtime_error("dagger: " + ckpt_path + " was written with another config");
        r0 = std::stoi(imit_meta_get(meta, "round"));
        e0 = std::stoi(imit_meta_get(meta, "epochs_done"));
        // A run can be continued with more rounds, never cut back: the model in the checkpoint
        // is already past the last round asked for.
        if (r0 > cfg.rounds + 1 || (r0 == cfg.rounds + 1 && e0 > 0))
            throw std::runtime_error("dagger: " + ckpt_path + " is already in round " +
                                     std::to_string(r0) + ", past rounds=" +
                                     std::to_string(cfg.rounds));
        global_epoch = std::stoi(imit_meta_get(meta, "global_epoch"));
        // Recorded now, not with the next checkpoint (see run_imit_training).
        resumes = imit_record_resume(
            cfg.out_dir, "at round " + std::to_string(r0) + " after epoch " + std::to_string(e0),
            fell_back);
        elapsed_before = std::stod(imit_meta_get(meta, "elapsed"));
        round_before = std::stod(imit_meta_get(meta, "round_elapsed"));
        partial.train_loss = std::stod(imit_meta_get(meta, "train_loss"));
        partial.steps = std::stoll(imit_meta_get(meta, "steps"));
        partial.samples = std::stoll(imit_meta_get(meta, "samples"));
        ctl_pass = std::stoi(imit_meta_get(meta, "ctl_pass"));
        ctl_pos = static_cast<size_t>(std::stoll(imit_meta_get(meta, "ctl_pos")));
        if (ctl_pass > 0) ctl_load_pass();
        load_dagger_states(states_path, static_cast<size_t>(r0), &collected, &dstates);
        for (const DState& d : dstates)
            add_state(d);
        truncate_text_file(log_path, static_cast<size_t>(r0) + 1);
        truncate_text_file(bench_path, static_cast<size_t>(r0) * train.size() + 1);
        std::ifstream in(log_path);
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line))
            res.rounds.push_back(parse_round_row(line));
        if (verbose)
            std::fprintf(stderr, "dagger: resuming at round %d after epoch %d (resume %d)\n", r0,
                         e0, resumes);
        {
            // imit_warm_up(): one discarded forward and backward pass before the first step.
            items.clear();
            part.clear();
            for (size_t b = 0; b < base_refs.size() && b < static_cast<size_t>(cfg.batch); b++) {
                const DRef& r = base_refs[b];
                items.push_back(ImitItem{&train[static_cast<size_t>(r.map)].maze,
                                         dstate(*r.o, r.o->t)});
                part.push_back(r.o);
            }
            const ObsBatch ob =
                encode_items(items.data(), static_cast<int64_t>(items.size()), cfg.H,
                             mcfg.obs_dist_plane, mcfg.obs_egocentric, cfg.threads);
            imit_warm_up(model, opt, ob, dmask(part));
        }
    }
    int stop_points = 0;
    auto stop_point = [&] {
        if (cfg.stop_after > 0 && ++stop_points >= cfg.stop_after)
            throw ImitStopped("dagger: stopped at stop point " + std::to_string(stop_points));
    };
    auto checkpoint = [&](int round, int epochs_done, const DaggerRoundRow& row, double round_el) {
        if (!cfg.resume) return;
        const double el =
            elapsed_before + std::chrono::duration<double>(clock::now() - t0).count();
        // Everything the checkpoint relies on is on disk before it: the rows of the finished
        // rounds and the model of the round that just ended.
        sync_path(log_path);
        sync_path(bench_path);
        if (epochs_done == 0 && round > 0)
            sync_path(cfg.out_dir + "/round_" + std::to_string(round - 1) + ".pt");
        save_imit_checkpoint(
            ckpt_path, model, opt,
            "round=" + std::to_string(round) + "\nepochs_done=" + std::to_string(epochs_done) +
                "\nglobal_epoch=" + std::to_string(global_epoch) + "\nelapsed=" + g17(el) + "\nround_elapsed=" +
                g17(round_el) + "\ntrain_loss=" + g17(row.train_loss) + "\nsteps=" +
                std::to_string(row.steps) + "\nsamples=" + std::to_string(row.samples) +
                "\nctl_pass=" + std::to_string(ctl_pass) + "\nctl_pos=" +
                std::to_string(ctl_pos) + "\nconfig=" + resume_config(cfg) + "\n");
        stop_point();
    };

    std::ofstream log(log_path, resumed ? std::ios::app : std::ios::trunc);
    std::ofstream bench(bench_path, resumed ? std::ios::app : std::ios::trunc);
    if (!resumed) {
        log << "round,epochs,new_states,agg_states,train_loss,trained_valid,heldout_valid,"
               "dagger_valid,collect_episodes,collect_capture_rate,collect_valid_rate,"
               "bench_episodes,bench_capture_rate,bench_forced,bench_valid_rate,seconds"
            << (ext ? ",steps,samples,skipped_heldout,skipped_bench" : "") << "\n";
        bench << "round,map,episodes,captures,capture_rate,onpolicy_forced,onpolicy_valid,"
                 "onpolicy_valid_rate\n";
        log.flush();
        bench.flush();
    }
    const Provenance prov = provenance(root);
    const std::string extra =
        "labels=" + cfg.labels + "\nobs=" +
        imit_obs_name(mcfg.obs_dist_plane, mcfg.obs_egocentric) + "\nseed=" +
        std::to_string(cfg.seed) + "\n";

    for (int r = r0; r <= cfg.rounds; r++) {
        const auto tr = clock::now();
        const bool first = resumed && r == r0;
        const double before = first ? round_before : 0.0;
        auto round_elapsed = [&] {
            return before + std::chrono::duration<double>(clock::now() - tr).count();
        };
        DaggerRoundRow row;
        if (first) row = partial;
        row.round = r;
        if (r > 0 && !control) {
            if (collected.size() < static_cast<size_t>(r)) {
                collected.push_back(collect(r));
                if (cfg.resume) {
                    save_dagger_states(states_path, collected, dstates);
                    stop_point();
                }
            }
            const CollectStats& st = collected[static_cast<size_t>(r) - 1];
            row.new_states = st.new_states;
            row.collect_episodes = st.episodes;
            row.collect_capture_rate = st.capture_rate;
            row.collect_valid_rate = st.valid_rate;
            row.skipped_heldout = st.skipped_heldout;
            row.skipped_bench = st.skipped_bench;
        }
        row.agg_states = static_cast<int64_t>(dagger_refs.size());
        const bool skip = r == 0 && !cfg.init.empty();
        row.epochs = skip ? 0 : (r == 0 ? cfg.epochs0 : cfg.round_epochs);
        // Control: the reference's gradient steps per epoch of this round.
        int64_t chunk = 0;
        if (control && r > 0 && row.epochs > 0) {
            int64_t agg = reference_agg_states(cfg.control_of, r);
            for (int waited = 0; agg < 0; waited += 5) {
                if (waited >= cfg.control_wait)
                    throw DaggerWaiting("dagger: round " + std::to_string(r) + " of the reference " +
                                        cfg.control_of + " is not there yet");
                std::this_thread::sleep_for(std::chrono::seconds(5));
                agg = reference_agg_states(cfg.control_of, r);
            }
            const int64_t n = static_cast<int64_t>(base_refs.size()) + agg;
            chunk = (n + cfg.batch - 1) / cfg.batch;
        }
        for (int e = (first ? e0 : 0) + 1; e <= row.epochs; e++) {
            const auto te = clock::now();
            const double lr = r == 0 ? cosine(cfg.lr, cfg.lr_final, e, row.epochs)
                                     : cosine(cfg.round_lr, cfg.round_lr_final, e, row.epochs);
            row.train_loss = chunk > 0 ? control_chunk(lr, chunk, row) : train_epoch(lr, row);
            checkpoint(r, e, row, round_elapsed());
            if (verbose && ext)
                std::fprintf(stderr, "dagger round %d epoch %d/%d: lr %.2e loss %.4f (%.0fs)\n", r,
                             e, row.epochs, lr, row.train_loss,
                             std::chrono::duration<double>(clock::now() - te).count());
        }
        row.trained_valid = valid_rate(base_refs);
        row.heldout_valid = valid_rate(heldout_refs);
        row.dagger_valid = valid_rate(dagger_refs);
        double cap_sum = 0.0;
        int64_t bvalid = 0;
        std::string bench_rows;
        for (size_t i = 0; i < train.size(); i++) {
            const ImitEpisodeRow er =
                run_imit_episodes(train[i].maze, *mc[i].pac, policy, *mc[i].bench, {}, cfg.H,
                                  cfg.eval_seed, cfg.eval_limit, nullptr, mc[i].ctx.get());
            cap_sum += er.capture_rate;
            row.bench_episodes += er.episodes;
            row.bench_forced += er.onpolicy.forced;
            bvalid += er.onpolicy.valid;
            std::ostringstream o;
            o << r << ',' << er.map << ',' << er.episodes << ',' << er.captures << ','
              << f6(er.capture_rate) << ',' << er.onpolicy.forced << ',' << er.onpolicy.valid
              << ',' << f6(er.onpolicy.valid_rate()) << '\n';
            bench_rows += o.str();
        }
        // All rows of a round at once, so a killed process leaves whole rounds only.
        bench << bench_rows;
        bench.flush();
        row.bench_capture_rate = cap_sum / static_cast<double>(train.size());
        row.bench_valid_rate =
            row.bench_forced ? static_cast<double>(bvalid) / static_cast<double>(row.bench_forced)
                             : 0.0;
        row.seconds = round_elapsed();
        std::ostringstream lo;
        lo << row.round << ',' << row.epochs << ',' << row.new_states << ',' << row.agg_states
           << ',' << f6(row.train_loss) << ',' << f6(row.trained_valid) << ','
           << f6(row.heldout_valid) << ',' << f6(row.dagger_valid) << ','
           << row.collect_episodes << ',' << f6(row.collect_capture_rate) << ','
           << f6(row.collect_valid_rate) << ',' << row.bench_episodes << ','
           << f6(row.bench_capture_rate) << ',' << row.bench_forced << ','
           << f6(row.bench_valid_rate) << ',' << f6(row.seconds);
        if (ext)
            lo << ',' << row.steps << ',' << row.samples << ',' << row.skipped_heldout << ','
               << row.skipped_bench;
        lo << '\n';
        log << lo.str();
        log.flush();
        stop_point();
        if (verbose)
            std::fprintf(stderr,
                         "dagger round %d: +%lld states (total %lld), loss %.4f | valid: trained "
                         "%.4f, held-out %.4f, dagger %.4f | collect: catch %.3f valid %.3f | "
                         "benchmark: catch %.3f, on-policy valid %.3f (%.0fs)\n",
                         r, static_cast<long long>(row.new_states),
                         static_cast<long long>(row.agg_states), row.train_loss,
                         row.trained_valid, row.heldout_valid, row.dagger_valid,
                         row.collect_capture_rate, row.collect_valid_rate,
                         row.bench_capture_rate, row.bench_valid_rate, row.seconds);
        model.save(cfg.out_dir + "/round_" + std::to_string(r) + ".pt", prov.summary(),
                   extra + "dagger_round=" + std::to_string(r) + "\n");
        res.rounds.push_back(row);
        checkpoint(r + 1, 0, DaggerRoundRow{}, 0.0);
    }
    model.save(cfg.out_dir + "/last.pt", prov.summary(),
               extra + "dagger_round=" + std::to_string(cfg.rounds) + "\n");
    res.wall_seconds = elapsed_before + std::chrono::duration<double>(clock::now() - t0).count();
    // Written last and renamed: the file marks a finished run.
    std::ofstream f(cfg.out_dir + "/dagger.txt.tmp");
    f << "# pm_imit dagger (results/imitdiag/PROTOCOL.md)\n";
    f << "parameters=" << res.parameters << "\nwall_seconds=" << f6(res.wall_seconds) << "\n";
    if (cfg.resume) {
        f << "resumes=" << resumes << "\n";
        if (const int fb = imit_count_fallbacks(cfg.out_dir))
            f << "checkpoint_fallbacks=" << fb << "\n";
    }
    for (const ImitMapData& d : train)
        f << "train_map " << d.maze.name() << " " << d.maze.file_sha256() << "\n";
    prov.write(f);
    f << "# config\n" << dagger_config_text(cfg);
    f.close();
    sync_path(cfg.out_dir + "/last.pt"); // the model before the file that says "finished"
    sync_rename(cfg.out_dir + "/dagger.txt.tmp", cfg.out_dir + "/dagger.txt");
    return res;
}

} // namespace pm
