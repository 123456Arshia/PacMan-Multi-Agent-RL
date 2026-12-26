#include "obs.hpp"

#include <algorithm>
#include <stdexcept>

namespace pm {

namespace {

void check(const Maze& m, const State& s, int slot, int H) {
    if (s.k < 1 || s.k > kMaxGhosts) throw std::invalid_argument("encode: k out of range");
    if (slot < 0 || slot >= s.k) throw std::invalid_argument("encode: slot out of range");
    if (H <= 0) throw std::invalid_argument("encode: H must be positive");
    if (s.pac < 0 || s.pac >= m.n()) throw std::invalid_argument("encode: Pac-Man off the maze");
    for (int j = 0; j < s.k; j++)
        if (s.ghost[j] < 0 || s.ghost[j] >= m.n())
            throw std::invalid_argument("encode: ghost off the maze");
}

// Torus roll applied while writing a plane: input cell (r, c) is written at
// ((r + dr) mod 20, (c + dc) mod 29), with 0 <= dr < 20 and 0 <= dc < 29. The identity (dr = dc =
// 0) is the allocentric encoding; for the egocentric one dr = (kEgoRow - r_self) mod 20 and
// dc = (kEgoCol - c_self) mod 29.
struct Roll {
    int dr = 0, dc = 0;
};

Roll roll_to_centre(int self_row, int self_col) {
    return {((kEgoRow - self_row) % kObsRows + kObsRows) % kObsRows,
            ((kEgoCol - self_col) % kObsCols + kObsCols) % kObsCols};
}

Roll roll_of(const Maze& m, const State& s, int slot, bool egocentric) {
    if (!egocentric) return {};
    const int g = s.ghost[slot];
    return roll_to_centre(m.row(g), m.col(g));
}

inline int at(const Roll& t, int r, int c) {
    int rr = r + t.dr, cc = c + t.dc;
    if (rr >= kObsRows) rr -= kObsRows;
    if (cc >= kObsCols) cc -= kObsCols;
    return rr * kObsCols + cc;
}

// dst <- src rolled by t (two contiguous segments per row; a plain copy for the identity).
void roll_copy(const float* src, float* dst, const Roll& t) {
    if (t.dr == 0 && t.dc == 0) {
        std::copy(src, src + kObsPlaneCells, dst);
        return;
    }
    const int split = kObsCols - t.dc; // input columns [0, split) move right by dc, the rest wrap
    for (int r = 0; r < kObsRows; r++) {
        const float* s = src + r * kObsCols;
        int rr = r + t.dr;
        if (rr >= kObsRows) rr -= kObsRows;
        float* d = dst + rr * kObsCols;
        std::copy(s, s + split, d + t.dc);
        std::copy(s + split, s + kObsCols, d);
    }
}

inline void mark(const Maze& m, float* plane, int cell, const Roll& t) {
    plane[at(t, m.row(cell), m.col(cell))] = 1.0f;
}

// plane[rolled (r, c)] = value(r, c) for every cell, without a per-cell wrap test: each input row
// is computed in order into a row buffer, then goes to one output row in two contiguous segments
// (columns [0, split) shifted right by dc, [split, 29) wrapped to the front).
template <class F> void write_rolled(float* plane, const Roll& t, F value) {
    const int split = kObsCols - t.dc;
    float row[kObsCols];
    for (int r = 0; r < kObsRows; r++) {
        int rr = r + t.dr;
        if (rr >= kObsRows) rr -= kObsRows;
        for (int c = 0; c < kObsCols; c++)
            row[c] = value(r, c);
        float* d = plane + rr * kObsCols;
        std::copy(row, row + split, d + t.dc);
        std::copy(row + split, row + kObsCols, d);
    }
}

void wall_plane(const Maze& m, float* plane, const Roll& t = Roll{}) {
    write_rolled(plane, t, [&](int r, int c) { return m.wall(r, c) ? 1.0f : 0.0f; });
}

// Planes 1-5 and ctx; plane 0 must already hold the walls and planes 1-5 must be zero.
void encode_agents(const Maze& m, const State& s, int slot, int H, float* planes, float* ctx,
                   const Roll& t) {
    mark(m, planes + 1 * kObsPlaneCells, s.pac, t);
    mark(m, planes + 2 * kObsPlaneCells, s.ghost[slot], t);
    int p = 3;
    for (int j = 0; j < kMaxGhosts; j++) {
        if (j == slot) continue;
        if (j < s.k) mark(m, planes + p * kObsPlaneCells, s.ghost[j], t);
        p++;
    }
    for (int j = 0; j < 4; j++)
        ctx[j] = j == slot ? 1.0f : 0.0f;
    ctx[4] = static_cast<float>(s.k) / 4.0f;
    ctx[5] = static_cast<float>(H - s.t) / static_cast<float>(H);
}

// The distance field written through the roll t.
void dist_plane_into(const Maze& m, int pac, float* plane, const Roll& t) {
    if (pac < 0 || pac >= m.n()) throw std::invalid_argument("encode: Pac-Man off the maze");
    // Maze::dist is the precomputed all-pairs table; the graph is undirected, so the row of
    // Pac-Man's cell holds dist(x, pac) for every cell x.
    const uint16_t* d = m.dist_row(pac);
    const float D = static_cast<float>(std::max(1, m.diameter()));
    write_rolled(plane, t, [&](int r, int c) {
        const int x = m.cell_of(r, c); // -1 for walls and cells outside the component
        return x < 0 ? 1.0f : static_cast<float>(d[x]) / D;
    });
}

void legal_into(const Maze& m, int cell, bool* out) {
    const uint8_t mask = ghost_legal(m, cell);
    for (int a = 0; a < kNumGhostActions; a++)
        out[a] = (mask >> a) & 1;
}

ObsBatch alloc(int64_t n, bool dist) {
    ObsBatch b;
    b.planes = torch::zeros({n, obs_planes(dist), kObsRows, kObsCols}, torch::kFloat32);
    b.ctx = torch::zeros({n, kObsCtx}, torch::kFloat32);
    b.legal = torch::zeros({n, kNumGhostActions}, torch::kBool);
    return b;
}

} // namespace

void encode_dist_plane(const Maze& m, int pac, float* plane) {
    dist_plane_into(m, pac, plane, Roll{});
}

void ego_roll(const float* src, float* dst, int self_row, int self_col) {
    if (self_row < 0 || self_row >= kObsRows || self_col < 0 || self_col >= kObsCols)
        throw std::invalid_argument("ego_roll: cell off the grid");
    roll_copy(src, dst, roll_to_centre(self_row, self_col));
}

void encode(const Maze& m, const State& s, int slot, int H, float* planes, float* ctx,
            bool dist_plane, bool egocentric) {
    check(m, s, slot, H);
    const Roll t = roll_of(m, s, slot, egocentric);
    std::fill(planes, planes + obs_plane_size(dist_plane), 0.0f);
    wall_plane(m, planes, t);
    encode_agents(m, s, slot, H, planes, ctx, t);
    if (dist_plane) dist_plane_into(m, s.pac, planes + kObsPlanes * kObsPlaneCells, t);
}

void legal_mask(const Maze& m, const State& s, int slot, bool* out) {
    if (slot < 0 || slot >= s.k) throw std::invalid_argument("legal_mask: slot out of range");
    legal_into(m, s.ghost[slot], out);
}

ObsBatch encode_batch(const Maze& m, const State* states, int64_t count, int H, bool dist_plane,
                      bool egocentric) {
    if (count <= 0) throw std::invalid_argument("encode_batch: empty batch");
    const int k = states[0].k;
    const int64_t size = obs_plane_size(dist_plane);
    ObsBatch b = alloc(count * k, dist_plane);
    float* planes = b.planes.data_ptr<float>();
    float* ctx = b.ctx.data_ptr<float>();
    bool* legal = b.legal.data_ptr<bool>();
    float walls[kObsPlaneCells];
    wall_plane(m, walls);
    float field[kObsPlaneCells]; // the distance field of the current state (unrolled)
    for (int64_t i = 0; i < count; i++) {
        const State& s = states[i];
        if (s.k != k) throw std::invalid_argument("encode_batch: mixed k");
        for (int slot = 0; slot < k; slot++) {
            check(m, s, slot, H);
            const Roll t = roll_of(m, s, slot, egocentric);
            const int64_t row = i * k + slot;
            float* pl = planes + row * size;
            roll_copy(walls, pl, t);
            encode_agents(m, s, slot, H, pl, ctx + row * kObsCtx, t);
            legal_into(m, s.ghost[slot], legal + row * kNumGhostActions);
            if (dist_plane) {
                // One distance field per state (it depends on Pac-Man only), copied (rolled) to
                // its slots.
                if (slot == 0) dist_plane_into(m, s.pac, field, Roll{});
                roll_copy(field, pl + kObsPlanes * kObsPlaneCells, t);
            }
        }
    }
    return b;
}

ObsBatch encode_batch_slot(const Maze& m, const State* states, int64_t count, int slot, int H,
                           bool dist_plane, bool egocentric) {
    if (count <= 0) throw std::invalid_argument("encode_batch_slot: empty batch");
    const int64_t size = obs_plane_size(dist_plane);
    ObsBatch b = alloc(count, dist_plane);
    float* planes = b.planes.data_ptr<float>();
    float* ctx = b.ctx.data_ptr<float>();
    bool* legal = b.legal.data_ptr<bool>();
    float walls[kObsPlaneCells];
    wall_plane(m, walls);
    for (int64_t i = 0; i < count; i++) {
        const State& s = states[i];
        check(m, s, slot, H);
        const Roll t = roll_of(m, s, slot, egocentric);
        float* pl = planes + i * size;
        roll_copy(walls, pl, t);
        encode_agents(m, s, slot, H, pl, ctx + i * kObsCtx, t);
        legal_into(m, s.ghost[slot], legal + i * kNumGhostActions);
        if (dist_plane) dist_plane_into(m, s.pac, pl + kObsPlanes * kObsPlaneCells, t);
    }
    return b;
}

ObsBatch select_slot(const ObsBatch& b, int k, int slot) {
    if (k == 1) return b; // exactly the same rows; avoids a copy
    const int64_t n = b.planes.size(0) / k;
    const auto idx = torch::arange(n, torch::kLong) * k + slot;
    return {b.planes.index_select(0, idx), b.ctx.index_select(0, idx),
            b.legal.index_select(0, idx)};
}

} // namespace pm
