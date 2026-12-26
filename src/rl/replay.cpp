#include "replay.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace pm {

Replay::Replay(int64_t capacity, int k) : capacity_(capacity), k_(k) {
    if (capacity <= 0) throw std::invalid_argument("Replay: capacity must be positive");
    if (k < 1 || k > kMaxGhosts) throw std::invalid_argument("Replay: k out of range");
    data_.resize(static_cast<size_t>(capacity));
}

namespace {

uint16_t cell16(int c) {
    if (c < 0 || c > std::numeric_limits<uint16_t>::max())
        throw std::invalid_argument("Replay: cell out of range");
    return static_cast<uint16_t>(c);
}

} // namespace

void Replay::push(const State& s, const int* actions, double reward, const State& s2, bool done,
                  CaptureType type, int map) {
    if (s.k != k_ || s2.k != k_) throw std::invalid_argument("Replay::push: wrong k");
    if (map < 0 || map > std::numeric_limits<uint16_t>::max())
        throw std::invalid_argument("Replay::push: map index out of range");
    ReplayEntry e;
    e.map = static_cast<uint16_t>(map);
    e.pac = cell16(s.pac);
    e.pac2 = cell16(s2.pac);
    for (int j = 0; j < k_ && j < kMaxGhosts; j++) {
        e.ghost[j] = cell16(s.ghost[j]);
        e.ghost2[j] = cell16(s2.ghost[j]);
        if (actions[j] < 0 || actions[j] > 3)
            throw std::invalid_argument("Replay::push: action out of range");
        e.act[j] = static_cast<uint8_t>(actions[j]);
    }
    e.t = cell16(s.t);
    e.t2 = cell16(s2.t);
    e.reward = static_cast<float>(reward);
    e.done = done ? 1 : 0;
    e.type = static_cast<uint8_t>(type);

    ReplayEntry& slot = data_[static_cast<size_t>(next_)];
    if (size_ == capacity_ && slot.type != 0) captures_--;
    slot = e;
    if (e.type != 0) captures_++;
    next_ = (next_ + 1) % capacity_;
    if (size_ < capacity_) size_++;
    pushed_++;
}

void Replay::restore(const std::vector<ReplayEntry>& entries, int64_t next, int64_t pushed) {
    const int64_t n = static_cast<int64_t>(entries.size());
    if (n > capacity_ || next < 0 || next >= capacity_ || pushed < n ||
        (n < capacity_ && next != n))
        throw std::invalid_argument("Replay::restore: state does not fit the buffer");
    std::copy(entries.begin(), entries.end(), data_.begin());
    size_ = n;
    next_ = next;
    pushed_ = pushed;
    captures_ = 0;
    for (const ReplayEntry& e : entries)
        captures_ += e.type != 0;
}

std::vector<int64_t> Replay::sample(int B, Stream& stream) const {
    if (size_ <= 0) throw std::logic_error("Replay::sample: empty buffer");
    if (B <= 0) throw std::invalid_argument("Replay::sample: B must be positive");
    std::vector<int64_t> idx(static_cast<size_t>(B));
    for (auto& i : idx)
        i = static_cast<int64_t>(stream.uniform(static_cast<uint64_t>(size_)));
    return idx;
}

State Replay::state(int64_t i) const {
    const ReplayEntry& e = at(i);
    State s;
    s.pac = e.pac;
    s.k = k_;
    s.t = e.t;
    for (int j = 0; j < k_; j++)
        s.ghost[j] = e.ghost[j];
    return s;
}

State Replay::next_state(int64_t i) const {
    const ReplayEntry& e = at(i);
    State s;
    s.pac = e.pac2;
    s.k = k_;
    s.t = e.t2;
    for (int j = 0; j < k_; j++)
        s.ghost[j] = e.ghost2[j];
    return s;
}

namespace {

bool same_state(const ReplayEntry& prev, const ReplayEntry& next, int k) {
    if (prev.pac2 != next.pac || prev.t2 != next.t) return false;
    for (int j = 0; j < k; j++)
        if (prev.ghost2[j] != next.ghost[j]) return false;
    return true;
}

} // namespace

namespace {

// Rows b*k + i of every active slot of states[b], each encoded with *mazes[b] (the multi-map form
// of encode_batch; the same values as encode_batch for one maze). With dist_plane, the distance
// plane of row b*k + i is the field of states[b]'s Pac-Man on *mazes[b]. With egocentric, every
// plane of row b*k + i is rolled by ghost i's cell in states[b] (obs.hpp).
ObsBatch encode_rows(const std::vector<const Maze*>& mazes, const std::vector<State>& states,
                     int H, bool dist_plane, bool egocentric) {
    const int64_t count = static_cast<int64_t>(states.size());
    const int k = states.front().k;
    const int64_t size = obs_plane_size(dist_plane);
    ObsBatch b;
    b.planes =
        torch::empty({count * k, obs_planes(dist_plane), kObsRows, kObsCols}, torch::kFloat32);
    b.ctx = torch::empty({count * k, kObsCtx}, torch::kFloat32);
    b.legal = torch::empty({count * k, kNumGhostActions}, torch::kBool);
    float* planes = b.planes.data_ptr<float>();
    float* ctx = b.ctx.data_ptr<float>();
    bool* legal = b.legal.data_ptr<bool>();
    float field[kObsPlaneCells]; // the distance field of the current state (unrolled)
    for (int64_t i = 0; i < count; i++) {
        const State& s = states[static_cast<size_t>(i)];
        const Maze& m = *mazes[static_cast<size_t>(i)];
        if (s.k != k) throw std::invalid_argument("build_batch: mixed k");
        for (int slot = 0; slot < k; slot++) {
            const int64_t row = i * k + slot;
            float* pl = planes + row * size;
            // encode() writes the 6 planes; the distance plane depends on Pac-Man only, so it is
            // computed once per state (slot 0) and copied (rolled) to the slots.
            encode(m, s, slot, H, pl, ctx + row * kObsCtx, false, egocentric);
            if (dist_plane) {
                float* dp = pl + kObsPlaneSize;
                if (slot == 0) encode_dist_plane(m, s.pac, field);
                if (egocentric) {
                    const int g = s.ghost[slot];
                    ego_roll(field, dp, m.row(g), m.col(g));
                } else {
                    std::copy(field, field + kObsPlaneCells, dp);
                }
            }
            legal_mask(m, s, slot, legal + row * kNumGhostActions);
        }
    }
    return b;
}

JointBatch build_batch_impl(const std::vector<const Maze*>& mazes, const Replay& r,
                            const std::vector<int64_t>& idx, int H, const NStep& ns) {
    if (idx.empty()) throw std::invalid_argument("build_batch: empty index list");
    if (mazes.empty()) throw std::invalid_argument("build_batch: no maze");
    for (const Maze* m : mazes)
        if (m == nullptr) throw std::invalid_argument("build_batch: null maze");
    if (ns.n < 1) throw std::invalid_argument("build_batch: n-step n must be >= 1");
    // shaped: a potential is on (the bfs term, the sight term or both). bonused: the per-step
    // sight bonus is on. With both sight keys 0 every expression below is the one before they
    // existed.
    const bool sight_pot = ns.sight_coef != 0.0;
    const bool shaped = ns.shaping_coef != 0.0 || sight_pot;
    const bool bonused = ns.sight_bonus != 0.0;
    if ((ns.n > 1 || shaped) && !(ns.gamma >= 0.0 && ns.gamma <= 1.0))
        throw std::invalid_argument("build_batch: n-step gamma must be in [0, 1]");
    if (!(ns.shaping_coef >= 0.0) || !std::isfinite(ns.shaping_coef))
        throw std::invalid_argument("build_batch: shaping_coef must be finite and >= 0");
    if (!(ns.sight_coef >= 0.0) || !std::isfinite(ns.sight_coef))
        throw std::invalid_argument("build_batch: sight_coef must be finite and >= 0");
    if (!(ns.sight_bonus >= 0.0) || !std::isfinite(ns.sight_bonus))
        throw std::invalid_argument("build_batch: sight_bonus must be finite and >= 0");
    const int64_t B = static_cast<int64_t>(idx.size());
    const int k = r.k();
    const bool multi = ns.n > 1;
    std::vector<State> s(idx.size()), s2(idx.size());
    std::vector<const Maze*> row_maze(idx.size());
    JointBatch jb;
    jb.B = B;
    jb.k = k;
    jb.nstep = ns.n;
    // The shaping term uses ns.gamma also for n = 1, so a shaped batch records it (Learner::update
    // checks it against the bootstrap gamma); an unshaped one-step batch keeps 0 as before.
    jb.gamma = (multi || shaped) ? ns.gamma : 0.0;
    jb.shaping_coef = ns.shaping_coef;
    jb.sight_coef = ns.sight_coef;
    jb.sight_bonus = ns.sight_bonus;
    jb.actions = torch::empty({B, k}, torch::kInt64);
    jb.reward = torch::empty({B}, torch::kFloat32);
    jb.done = torch::empty({B}, torch::kBool);
    if (multi) {
        jb.discount = torch::empty({B}, torch::kFloat32);
        jb.steps = torch::empty({B}, torch::kInt64);
    }
    auto* act = jb.actions.data_ptr<int64_t>();
    auto* rew = jb.reward.data_ptr<float>();
    auto* done = jb.done.data_ptr<bool>();
    float* disc = multi ? jb.discount.data_ptr<float>() : nullptr;
    int64_t* steps = multi ? jb.steps.data_ptr<int64_t>() : nullptr;
    if (shaped) jb.shaping = torch::empty({B}, torch::kFloat32);
    float* shp = shaped ? jb.shaping.data_ptr<float>() : nullptr;
    if (bonused) jb.bonus = torch::empty({B}, torch::kFloat32);
    float* bon = bonused ? jb.bonus.data_ptr<float>() : nullptr;
    // Potential of a non-terminal state on maze rm: the bfs term, plus the sight term when on.
    auto potential = [&](const Maze& rm, const State& st) {
        const double phi = shaping_potential(rm, st, ns.shaping_coef);
        return sight_pot ? phi + sight_potential(rm, st, ns.sight_coef) : phi;
    };
    // Potential-based shaping of row b (shaping.hpp): R + gamma^m (done ? 0 : Phi(s_m)) - Phi(s_0)
    // on the row's maze. Only called when shaped, so coef = 0 leaves every value untouched.
    auto shape = [&](int64_t b, double R, double gamma_m, bool terminal) {
        const Maze& rm = *row_maze[static_cast<size_t>(b)];
        const double phi0 = potential(rm, s[static_cast<size_t>(b)]);
        const double phim = terminal ? 0.0 : potential(rm, s2[static_cast<size_t>(b)]);
        const double Rs = shaped_return(R, gamma_m, terminal, phi0, phim);
        rew[b] = static_cast<float>(Rs);
        shp[b] = static_cast<float>(Rs - R);
    };
    // Sight bonus of the step stored at entry j (variant B): b * sight(s') for a non-terminal s'.
    auto step_bonus = [&](const Maze& rm, int64_t j) {
        return r.at(j).done != 0 ? 0.0 : ns.sight_bonus * sight_fraction(rm, r.next_state(j));
    };
    const int64_t cap = r.capacity();
    const int64_t newest = r.pushed() > 0 ? (r.pushed() - 1) % cap : -1;
    for (int64_t b = 0; b < B; b++) {
        const int64_t i = idx[static_cast<size_t>(b)];
        if (i < 0 || i >= r.size()) throw std::out_of_range("build_batch: index out of range");
        s[static_cast<size_t>(b)] = r.state(i);
        const ReplayEntry& e = r.at(i);
        if (e.map >= mazes.size())
            throw std::out_of_range("build_batch: replay entry has map index " +
                                    std::to_string(e.map) + " but only " +
                                    std::to_string(mazes.size()) + " maze(s) were given");
        row_maze[static_cast<size_t>(b)] = mazes[e.map];
        for (int j = 0; j < k; j++)
            act[b * k + j] = e.act[j];
        if (!multi) {
            s2[static_cast<size_t>(b)] = r.next_state(i);
            rew[b] = e.reward;
            done[b] = e.done != 0;
            if (bonused) {
                const double bs = step_bonus(*mazes[e.map], i);
                const double Rb = static_cast<double>(e.reward) + bs;
                bon[b] = static_cast<float>(bs);
                rew[b] = static_cast<float>(Rb);
                if (shaped) shape(b, Rb, ns.gamma, e.done != 0);
            } else if (shaped) {
                shape(b, static_cast<double>(e.reward), ns.gamma, e.done != 0);
            }
            continue;
        }
        int64_t last = i;
        double R = e.reward;
        double gp = ns.gamma; // gamma^m after m summed rewards
        double bs = bonused ? step_bonus(*mazes[e.map], i) : 0.0; // discounted bonus sum
        bool d = e.done != 0;
        int mstep = 1;
        while (mstep < ns.n && !d && last != newest) {
            const int64_t nx = (last + 1) % cap;
            const ReplayEntry& f = r.at(nx);
            if (!same_state(r.at(last), f, k))
                throw std::logic_error("build_batch: replay entries are not consecutive steps "
                                       "of one episode (n-step return)");
            // A window lies inside one episode, hence on one map.
            if (f.map != e.map)
                throw std::logic_error("build_batch: n-step window crosses maps (map index " +
                                       std::to_string(e.map) + " then " + std::to_string(f.map) +
                                       ")");
            R += gp * static_cast<double>(f.reward);
            if (bonused) bs += gp * step_bonus(*mazes[e.map], nx);
            gp *= ns.gamma;
            d = f.done != 0;
            last = nx;
            mstep++;
        }
        s2[static_cast<size_t>(b)] = r.next_state(last);
        rew[b] = static_cast<float>(R);
        done[b] = d;
        disc[b] = static_cast<float>(gp);
        steps[b] = mstep;
        if (bonused) {
            // The true return R stays summed on its own; the bonus sum is added once.
            const double Rb = R + bs;
            bon[b] = static_cast<float>(bs);
            rew[b] = static_cast<float>(Rb);
            if (shaped) shape(b, Rb, gp, d);
        } else if (shaped) {
            shape(b, R, gp, d);
        }
    }
    if (mazes.size() == 1) {
        // Single map: the original batch encoder (identical values, one wall plane per batch).
        jb.obs = encode_batch(*mazes.front(), s, H, ns.dist_plane, ns.egocentric);
        jb.next_obs = encode_batch(*mazes.front(), s2, H, ns.dist_plane, ns.egocentric);
    } else {
        jb.obs = encode_rows(row_maze, s, H, ns.dist_plane, ns.egocentric);
        jb.next_obs = encode_rows(row_maze, s2, H, ns.dist_plane, ns.egocentric);
    }
    jb.egocentric = ns.egocentric;
    return jb;
}

} // namespace

JointBatch build_batch(const Maze& m, const Replay& r, const std::vector<int64_t>& idx, int H,
                       const NStep& ns) {
    return build_batch_impl({&m}, r, idx, H, ns);
}

JointBatch build_batch(const std::vector<const Maze*>& mazes, const Replay& r,
                       const std::vector<int64_t>& idx, int H, const NStep& ns) {
    return build_batch_impl(mazes, r, idx, H, ns);
}

} // namespace pm
