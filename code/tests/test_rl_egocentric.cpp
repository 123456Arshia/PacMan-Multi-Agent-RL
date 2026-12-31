// Egocentric observation (obs.hpp; trainer key obs_egocentric): every plane of ghost i's
// observation rolled over the 20x29 torus so that ghost i's cell lands at (kEgoRow, kEgoCol) =
// (10, 14):
//   (1) roll correctness on bordered and wrap maps, for every slot: walls, Pac-Man, self,
//       teammates and the distance plane against an independent reference roll, hand-computed
//       cells, the ghost's 3x3 neighbourhood at rows 9-11 / columns 13-15 (it matches the legal
//       mask), ctx and legal unchanged; the three encoders (encode, encode_batch,
//       encode_batch_slot) agree;
//   (2) un-rolling the egocentric encoding recovers the allocentric one exactly;
//   (3) multi-map batches: s and s' of every row rolled by that row's own ghost position at that
//       state, on its own maze; the learner refuses a batch of the other setting;
//   (4) snapshot round trip (ego, ego+dist) through make_eval_policy, refusal on mismatch; the old
//       6-plane fixture still loads with identical Q; untrained:<arm>[:seed][:dist][:ego] specs;
//   (5) config parsing (trainer, imitation), a short multi-map training run and imitation runs;
//   (6) invariance: translating a whole wrap map (torus shift) and every position by one offset
//       gives the identical egocentric observation.
#include "exact/exact.hpp"
#include "exact/opponents.hpp"
#include "rl/evaluate.hpp"
#include "rl/imitate.hpp"
#include "rl/learner.hpp"
#include "rl/net.hpp"
#include "rl/obs.hpp"
#include "rl/replay.hpp"
#include "rl/trainer.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"
#include "sim/startset.hpp"
#include "test_sim_wrap_maps.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// LibTorch defines a fatal CHECK macro; the harness macros must win.
#undef CHECK
#include "harness.hpp"

using namespace pm;
namespace fs = std::filesystem;

namespace {

const std::string kRoot = PM_SOURCE_DIR;

std::string ego_tmp_dir(const std::string& name) {
    const fs::path d = fs::temp_directory_path() / "pm_test_rl_egocentric" / name;
    fs::remove_all(d);
    fs::create_directories(d);
    return d.string();
}

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void write_text(const std::string& path, const std::string& text) {
    std::ofstream f(path);
    f << text;
}

int mod(int a, int n) {
    return ((a % n) + n) % n;
}

// Reference roll, written independently of obs.cpp from the specification:
// out[(r + 10 - r0) mod 20][(c + 14 - c0) mod 29] = in[r][c].
void ref_roll(const float* in, float* out, int r0, int c0) {
    for (int r = 0; r < kObsRows; r++)
        for (int c = 0; c < kObsCols; c++)
            out[mod(r + 10 - r0, 20) * kObsCols + mod(c + 14 - c0, 29)] = in[r * kObsCols + c];
}

// Its inverse: out[r][c] = in[(r + 10 - r0) mod 20][(c + 14 - c0) mod 29].
void ref_unroll(const float* in, float* out, int r0, int c0) {
    for (int r = 0; r < kObsRows; r++)
        for (int c = 0; c < kObsCols; c++)
            out[r * kObsCols + c] = in[mod(r + 10 - r0, 20) * kObsCols + mod(c + 14 - c0, 29)];
}

struct Enc {
    std::vector<float> planes, ctx;
};

Enc enc(const Maze& m, const State& s, int slot, int H, bool dist, bool ego) {
    Enc e;
    e.planes.assign(static_cast<size_t>(obs_plane_size(dist)), -3.0f);
    e.ctx.assign(kObsCtx, -3.0f);
    encode(m, s, slot, H, e.planes.data(), e.ctx.data(), dist, ego);
    return e;
}

float cell_at(const std::vector<float>& planes, int p, int r, int c) {
    return planes[static_cast<size_t>(p * kObsPlaneCells + r * kObsCols + c)];
}

// Bordered corridor: row 1, columns 1..len free.
Maze corridor_maze(int len) {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 1; c <= len; c++)
        g[1][static_cast<size_t>(c)] = '0';
    g[1][1] = 'p';
    return test::wrap::maze_from_grid(g, "corridor");
}

// Borderless ring: row 1 spans the full width, joined by the wrap edge (1,0)-(1,28).
Maze ring_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 0; c < Maze::kCols; c++)
        g[1][static_cast<size_t>(c)] = '0';
    g[1][0] = 'p';
    return test::wrap::maze_from_grid(g, "ring");
}

// The grid of `g` translated by (a, b) on the torus.
std::vector<std::string> shift_grid(const std::vector<std::string>& g, int a, int b) {
    std::vector<std::string> out(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int r = 0; r < Maze::kRows; r++)
        for (int c = 0; c < Maze::kCols; c++)
            out[static_cast<size_t>(mod(r + a, 20))][static_cast<size_t>(mod(c + b, 29))] =
                g[static_cast<size_t>(r)][static_cast<size_t>(c)];
    return out;
}

std::vector<std::string> grid_of(const Maze& m) {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int r = 0; r < Maze::kRows; r++)
        for (int c = 0; c < Maze::kCols; c++)
            if (!m.wall(r, c)) g[static_cast<size_t>(r)][static_cast<size_t>(c)] = '0';
    return g;
}

// The full check of one egocentric observation against the allocentric one: every plane is the
// reference roll of the allocentric plane, un-rolling recovers it, ctx is unchanged, the self
// plane is the single 1 at (10, 14), and the ghost's 3x3 neighbourhood (rows 9-11, columns
// 13-15) shows exactly its legal moves. Returns the number of failed checks.
int check_ego(const Maze& m, const State& s, int slot, int H, bool dist) {
    int bad = 0;
    const Enc allo = enc(m, s, slot, H, dist, false);
    const Enc ego = enc(m, s, slot, H, dist, true);
    const int g = s.ghost[slot];
    const int r0 = m.row(g), c0 = m.col(g);
    std::vector<float> want(kObsPlaneCells), back(kObsPlaneCells);
    for (int p = 0; p < obs_planes(dist); p++) {
        const float* a = allo.planes.data() + p * kObsPlaneCells;
        const float* e = ego.planes.data() + p * kObsPlaneCells;
        ref_roll(a, want.data(), r0, c0);
        if (std::memcmp(want.data(), e, sizeof(float) * kObsPlaneCells)) bad++;
        ref_unroll(e, back.data(), r0, c0);
        if (std::memcmp(back.data(), a, sizeof(float) * kObsPlaneCells)) bad++;
        // The library's own roll agrees with the reference.
        std::vector<float> lib(kObsPlaneCells, -1.0f);
        ego_roll(a, lib.data(), r0, c0);
        if (lib != want) bad++;
    }
    if (allo.ctx != ego.ctx) bad++;
    // Self plane: exactly one 1, at (10, 14).
    float self_sum = 0;
    for (int i = 0; i < kObsPlaneCells; i++)
        self_sum += ego.planes[static_cast<size_t>(2 * kObsPlaneCells + i)];
    if (self_sum != 1.0f || cell_at(ego.planes, 2, kEgoRow, kEgoCol) != 1.0f) bad++;
    // Pac-Man and teammates at their rolled cells.
    auto rolled_one = [&](int plane, int cell) {
        return cell_at(ego.planes, plane, mod(m.row(cell) + 10 - r0, 20),
                       mod(m.col(cell) + 14 - c0, 29)) == 1.0f;
    };
    if (!rolled_one(1, s.pac)) bad++;
    int p = 3;
    for (int j = 0; j < kMaxGhosts; j++) {
        if (j == slot) continue;
        if (j < s.k && !rolled_one(p, s.ghost[j])) bad++;
        p++;
    }
    // Neighbourhood: UP (9, 14), DOWN (11, 14), LEFT (10, 13), RIGHT (10, 15) are free walls-plane
    // cells exactly when the move is legal (across wrap edges too).
    bool legal[4];
    legal_mask(m, s, slot, legal);
    const int nr[4] = {9, 11, 10, 10}, nc[4] = {14, 14, 13, 15};
    for (int a = 0; a < 4; a++)
        if ((cell_at(ego.planes, 0, nr[a], nc[a]) == 0.0f) != legal[a]) bad++;
    return bad;
}

// Pushes `count` joint steps of whole episodes (protocol-R starts, epsilon-perturbed G2 against
// P1, done on CAPTURE / TIMEOUT); episode e plays on mazes[e % mazes.size()] with that map index.
void fill_episodes(const std::vector<const Maze*>& mazes, Replay& r, int64_t count, int H,
                   uint64_t seed) {
    auto pac = make_scripted_pacman("P1");
    auto team = make_ghost_team("G2:0.3");
    int64_t pushed = 0;
    for (uint64_t e = 0; pushed < count; e++) {
        const int mi = static_cast<int>(e % mazes.size());
        const Maze& m = *mazes[static_cast<size_t>(mi)];
        Stream st(stream_key("test-rl-egocentric", seed, e));
        State s = sample_start(m, r.k(), st);
        while (pushed < count) {
            const int pa = pac->act(m, s, st);
            int ga[4] = {0, 0, 0, 0};
            team->act(m, s, st, ga);
            const StepResult sr = step(m, s, pa, ga, H);
            r.push(s, ga, sr.reward, sr.next, sr.done, sr.type, mi);
            pushed++;
            if (sr.done) break;
            s = sr.next;
        }
    }
}

// True if rows [row0, row0 + k) of `ob` equal encode(..., dist, ego) of s on m.
bool rows_match(const ObsBatch& ob, int64_t row0, const Maze& m, const State& s, int H, bool dist,
                bool ego) {
    const int size = obs_plane_size(dist);
    if (ob.planes.size(1) != obs_planes(dist)) return false;
    const float* P = ob.planes.data_ptr<float>();
    const float* C = ob.ctx.data_ptr<float>();
    const bool* L = ob.legal.data_ptr<bool>();
    for (int slot = 0; slot < s.k; slot++) {
        const int64_t row = row0 + slot;
        const Enc e = enc(m, s, slot, H, dist, ego);
        if (std::memcmp(e.planes.data(), P + row * size, sizeof(float) * size)) return false;
        if (std::memcmp(e.ctx.data(), C + row * kObsCtx, sizeof(float) * kObsCtx)) return false;
        bool lg[4];
        legal_mask(m, s, slot, lg);
        for (int a = 0; a < 4; a++)
            if (lg[a] != L[row * 4 + a]) return false;
    }
    return true;
}

LearnerConfig make_cfg(Arm arm, int k, int H, bool dist, bool ego, uint64_t seed) {
    LearnerConfig c;
    c.arm = arm;
    c.k = k;
    c.H = H;
    c.gamma = 0.99;
    c.lr = 1e-3;
    c.nstep = 3;
    c.seed = seed;
    c.threads = 1;
    c.obs_dist_plane = dist;
    c.obs_egocentric = ego;
    return c;
}

bool same_params(const torch::nn::Module& a, const torch::nn::Module& b) {
    const auto pa = a.parameters(), pb = b.parameters();
    if (pa.size() != pb.size()) return false;
    for (size_t i = 0; i < pa.size(); i++)
        if (!pa[i].sizes().equals(pb[i].sizes()) || !torch::equal(pa[i], pb[i])) return false;
    return true;
}

template <class E, class F> bool throws_as(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

Learner& learner_of(EvalPolicy& p) {
    auto* o = dynamic_cast<OwningLearnedPolicy*>(&p);
    if (!o) throw std::logic_error("not a learned policy");
    return o->learner();
}

} // namespace

// ---------------------------------------------------------------------------------------------
// (1) Roll correctness, (2) un-rolling

PM_TEST(rl_ego_constants_and_specs) {
    CHECK_EQ(kEgoRow, 10);
    CHECK_EQ(kEgoCol, 14);
    // conv1 (3x3, stride 2, padding 1) output cell (5, 7) reads input rows 2*5-1 .. 2*5+1 and
    // columns 2*7-1 .. 2*7+1: exactly the 3x3 neighbourhood of (10, 14).
    CHECK_EQ(2 * 5 - 1, kEgoRow - 1);
    CHECK_EQ(2 * 7 + 1, kEgoCol + 1);
    // Spec strings: the allocentric ones are unchanged, the egocentric ones are distinct.
    CHECK_EQ(std::string(obs_spec_version(false)), std::string(kObsSpecVersion));
    CHECK_EQ(std::string(obs_spec_version(true)), std::string(kObsSpecVersionDist));
    CHECK_EQ(std::string(obs_spec_version(false, false)), std::string(kObsSpecVersion));
    CHECK_EQ(std::string(obs_spec_version(true, false)), std::string(kObsSpecVersionDist));
    CHECK_EQ(std::string(obs_spec_version(false, true)), std::string(kObsSpecVersionEgo));
    CHECK_EQ(std::string(obs_spec_version(true, true)), std::string(kObsSpecVersionDistEgo));
    CHECK_EQ(std::string(kObsSpecVersionEgo).rfind("obs-v1+ego ", 0), size_t{0});
    CHECK_EQ(std::string(kObsSpecVersionDistEgo).rfind("obs-v1+dist+ego ", 0), size_t{0});
    const std::string all[4] = {kObsSpecVersion, kObsSpecVersionDist, kObsSpecVersionEgo,
                                kObsSpecVersionDistEgo};
    for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++)
            CHECK(all[i] != all[j]);
    SnapshotMeta m;
    const bool want_dist[4] = {false, true, false, true}, want_ego[4] = {false, false, true, true};
    for (int i = 0; i < 4; i++) {
        m.obs_spec = all[i];
        CHECK_EQ(snapshot_obs_dist_plane(m), want_dist[i]);
        CHECK_EQ(snapshot_obs_egocentric(m), want_ego[i]);
    }
    m.obs_spec = "obs-v1+ego";
    CHECK(throws_as<std::runtime_error>([&] { snapshot_obs_egocentric(m); }));
    CHECK(throws_as<std::runtime_error>([&] { snapshot_obs_dist_plane(m); }));
}

PM_TEST(rl_ego_hand_computed_cells) {
    const int H = 100;
    // Bordered corridor (row 1, columns 1..10): ghost 0 at (1, 1), ghost 1 at (1, 5), Pac-Man at
    // (1, 10). Roll (dr, dc) = (9, 13).
    const Maze cor = corridor_maze(10);
    State s;
    s.k = 2;
    s.t = 0;
    s.pac = cor.cell_of(1, 10);
    s.ghost[0] = cor.cell_of(1, 1);
    s.ghost[1] = cor.cell_of(1, 5);
    const Enc e = enc(cor, s, 0, H, true, true);
    CHECK_EQ(cell_at(e.planes, 2, 10, 14), 1.0f); // self
    CHECK_EQ(cell_at(e.planes, 1, 10, 23), 1.0f); // Pac-Man (1, 10) -> (10, 23)
    CHECK_EQ(cell_at(e.planes, 3, 10, 18), 1.0f); // teammate (1, 5) -> (10, 18)
    CHECK_EQ(cell_at(e.planes, 0, 9, 13), 1.0f);  // wall (0, 0) -> (9, 13)
    CHECK_EQ(cell_at(e.planes, 0, 10, 14), 0.0f); // own cell is free
    CHECK_EQ(cell_at(e.planes, 0, 10, 13), 1.0f); // (1, 0) is the border wall left of the ghost
    CHECK_EQ(cell_at(e.planes, 0, 10, 15), 0.0f); // (1, 2) free
    CHECK_EQ(cell_at(e.planes, 0, 9, 14), 1.0f);  // (0, 1) wall above
    CHECK_EQ(cell_at(e.planes, 0, 11, 14), 1.0f); // (2, 1) wall below
    // Distance plane (D = 9): Pac-Man's cell 0, the ghost's cell 9/9 = 1, (1, 5) at 5/9.
    CHECK_EQ(cell_at(e.planes, 6, 10, 23), 0.0f);
    CHECK_EQ(cell_at(e.planes, 6, 10, 14), 1.0f);
    CHECK_EQ(cell_at(e.planes, 6, 10, 18), 5.0f / 9.0f);
    // The outer wall row 19 of the bordered map appears inside the window: (19, c) -> (8, c+13).
    for (int c = 0; c < 29; c++)
        CHECK_EQ(cell_at(e.planes, 0, 8, mod(c + 13, 29)), 1.0f);
    // Ghost 1 (at (1, 5)): roll (9, 9); teammate (ghost 0, at (1, 1)) -> (10, 10).
    const Enc e1 = enc(cor, s, 1, H, false, true);
    CHECK_EQ(cell_at(e1.planes, 2, 10, 14), 1.0f);
    CHECK_EQ(cell_at(e1.planes, 3, 10, 10), 1.0f);
    CHECK_EQ(cell_at(e1.planes, 1, 10, 19), 1.0f);

    // Borderless ring (row 1, full width): ghost at (1, 28), Pac-Man at (1, 0) across the wrap
    // edge: in the egocentric frame Pac-Man is the right-hand neighbour (10, 15).
    const Maze ring = ring_maze();
    REQUIRE(ring.wraps());
    State w;
    w.k = 1;
    w.t = 3;
    w.pac = ring.cell_of(1, 0);
    w.ghost[0] = ring.cell_of(1, 28);
    const Enc ew = enc(ring, w, 0, H, true, true);
    CHECK_EQ(cell_at(ew.planes, 2, 10, 14), 1.0f);
    CHECK_EQ(cell_at(ew.planes, 1, 10, 15), 1.0f);
    CHECK_EQ(cell_at(ew.planes, 0, 10, 15), 0.0f);
    CHECK_EQ(cell_at(ew.planes, 0, 10, 13), 0.0f);
    // Row 1 is free across the whole window; the distance plane is 1/D right of the ghost.
    for (int c = 0; c < 29; c++)
        CHECK_EQ(cell_at(ew.planes, 0, 10, c), 0.0f);
    CHECK_EQ(cell_at(ew.planes, 6, 10, 15), 0.0f);
    CHECK_EQ(cell_at(ew.planes, 6, 10, 14), 1.0f / 14.0f);
    CHECK_EQ(check_ego(ring, w, 0, H, true), 0);
    CHECK_EQ(check_ego(cor, s, 0, H, true), 0);
    CHECK_EQ(check_ego(cor, s, 1, H, true), 0);
}

PM_TEST(rl_ego_roll_bordered_and_wrap) {
    const int H = 100;
    const Maze a = Maze::load(test::data_path("maps/loops_a.txt"));
    const Maze rb = Maze::load(test::data_path("maps/e3/train/rooms_b_s1001.txt"));
    const Maze w = Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"));
    const Maze tw = test::wrap::tiny_wrap_maze();
    const Maze gw = test::wrap::grid_wrap_maze();
    REQUIRE(!a.wraps());
    REQUIRE(!rb.wraps());
    REQUIRE(w.wraps());
    REQUIRE(tw.wraps());
    REQUIRE(gw.wraps());
    int checked = 0, bad = 0, moved = 0;
    for (const Maze* m : {&a, &rb, &w, &tw, &gw}) {
        for (int k : {1, 2, 3, 4}) {
            for (uint64_t i = 0; i < 12; i++) {
                Stream st(stream_key("ego-roll", static_cast<uint64_t>(k), i));
                State s = sample_start(*m, k, st);
                s.t = static_cast<int>(i * 7 % H);
                for (int slot = 0; slot < k; slot++) {
                    for (bool dist : {false, true}) {
                        bad += check_ego(*m, s, slot, H, dist);
                        checked++;
                    }
                    const int g = s.ghost[slot];
                    if (m->row(g) != kEgoRow || m->col(g) != kEgoCol) moved++;
                }
                // The batch encoders agree with encode() row by row.
                for (bool dist : {false, true}) {
                    const ObsBatch b = encode_batch(*m, &s, 1, H, dist, true);
                    if (!rows_match(b, 0, *m, s, H, dist, true)) bad++;
                    for (int slot = 0; slot < k; slot++) {
                        const ObsBatch bs = encode_batch_slot(*m, &s, 1, slot, H, dist, true);
                        const Enc e = enc(*m, s, slot, H, dist, true);
                        if (std::memcmp(e.planes.data(), bs.planes.data_ptr<float>(),
                                        sizeof(float) * e.planes.size()))
                            bad++;
                        if (!torch::equal(bs.ctx[0], b.ctx[slot])) bad++;
                    }
                    // The allocentric flag (default) is the encoding without the roll.
                    const ObsBatch b0 = encode_batch(*m, &s, 1, H, dist);
                    if (!rows_match(b0, 0, *m, s, H, dist, false)) bad++;
                }
            }
        }
    }
    CHECK_EQ(bad, 0);
    CHECK(checked >= 5 * 10 * 12 * 2);
    CHECK(moved > 100); // the roll is not the identity on these states
}

PM_TEST(rl_ego_batch_of_many_states) {
    // encode_batch over many states (one wall plane and one distance field per batch / state, then
    // rolled per row) equals encode() per row, with and without the distance plane.
    const int H = 100;
    const Maze w = Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"));
    std::vector<State> states;
    for (uint64_t i = 0; i < 40; i++) {
        Stream st(stream_key("ego-batch", 0, i));
        states.push_back(sample_start(w, 3, st));
    }
    for (bool dist : {false, true}) {
        const ObsBatch b = encode_batch(w, states, H, dist, true);
        CHECK_EQ(b.planes.size(0), int64_t{120});
        int bad = 0;
        for (size_t i = 0; i < states.size(); i++)
            if (!rows_match(b, static_cast<int64_t>(i) * 3, w, states[i], H, dist, true)) bad++;
        CHECK_EQ(bad, 0);
        // Self plane: every row has its single 1 at (10, 14).
        CHECK(torch::equal(b.planes.select(1, 2).sum({1, 2}), torch::ones({120})));
        CHECK(torch::equal(b.planes.select(1, 2).select(1, kEgoRow).select(1, kEgoCol),
                           torch::ones({120})));
    }
}

// ---------------------------------------------------------------------------------------------
// (3) Multi-map batches

PM_TEST(rl_ego_multimap_batch_rows) {
    const int H = 100;
    const Maze a = Maze::load(test::data_path("maps/e3/train/rooms_b_s1001.txt"));
    const Maze w = Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"));
    REQUIRE(!a.wraps());
    REQUIRE(w.wraps());
    const std::vector<const Maze*> mazes = {&a, &w};
    Replay r(3000, 2);
    fill_episodes(mazes, r, 3000, H, 4);
    Stream st(stream_key("replay-sample", 4, 0));
    const std::vector<int64_t> idx = r.sample(256, st);
    for (bool dist : {false, true}) {
        for (int n : {1, 3}) {
            const JointBatch jb = build_batch(mazes, r, idx, H, NStep{n, 0.99, 0.0, dist, true});
            const JointBatch ja = build_batch(mazes, r, idx, H, NStep{n, 0.99, 0.0, dist, false});
            CHECK(jb.egocentric);
            CHECK(!ja.egocentric);
            CHECK_EQ(jb.obs.planes.size(1), int64_t{obs_planes(dist)});
            CHECK(torch::equal(jb.reward, ja.reward));
            CHECK(torch::equal(jb.done, ja.done));
            CHECK(torch::equal(jb.actions, ja.actions));
            CHECK(torch::equal(jb.obs.ctx, ja.obs.ctx));
            CHECK(torch::equal(jb.obs.legal, ja.obs.legal));
            CHECK(torch::equal(jb.next_obs.legal, ja.next_obs.legal));
            int rows[2] = {0, 0};
            int bad_obs = 0, bad_next = 0, bad_unroll = 0, ghost_moved = 0;
            const int size = obs_plane_size(dist);
            const float* EO = jb.obs.planes.data_ptr<float>();
            const float* EN = jb.next_obs.planes.data_ptr<float>();
            const float* AO = ja.obs.planes.data_ptr<float>();
            const float* AN = ja.next_obs.planes.data_ptr<float>();
            std::vector<float> back(kObsPlaneCells);
            for (size_t b = 0; b < idx.size(); b++) {
                const int64_t i = idx[b];
                const int mi = r.map_index(i);
                rows[mi]++;
                const Maze& m = *mazes[static_cast<size_t>(mi)];
                int64_t last = i;
                if (n > 1)
                    last =
                        (i + jb.steps[static_cast<int64_t>(b)].item<int64_t>() - 1) % r.capacity();
                const State s0 = r.state(i), s1 = r.next_state(last);
                if (!rows_match(jb.obs, static_cast<int64_t>(b) * 2, m, s0, H, dist, true))
                    bad_obs++;
                if (!rows_match(jb.next_obs, static_cast<int64_t>(b) * 2, m, s1, H, dist, true))
                    bad_next++;
                // Un-rolling each row by its own ghost's cell at that state gives the allocentric
                // batch: s rows by s's positions, s' rows by s''s positions.
                for (int slot = 0; slot < 2; slot++) {
                    const int64_t row = static_cast<int64_t>(b) * 2 + slot;
                    const int g0 = s0.ghost[slot], g1 = s1.ghost[slot];
                    if (g0 != g1) ghost_moved++;
                    for (int p = 0; p < obs_planes(dist); p++) {
                        ref_unroll(EO + row * size + p * kObsPlaneCells, back.data(), m.row(g0),
                                   m.col(g0));
                        if (std::memcmp(back.data(), AO + row * size + p * kObsPlaneCells,
                                        sizeof(float) * kObsPlaneCells))
                            bad_unroll++;
                        ref_unroll(EN + row * size + p * kObsPlaneCells, back.data(), m.row(g1),
                                   m.col(g1));
                        if (std::memcmp(back.data(), AN + row * size + p * kObsPlaneCells,
                                        sizeof(float) * kObsPlaneCells))
                            bad_unroll++;
                    }
                }
            }
            CHECK_EQ(bad_obs, 0);
            CHECK_EQ(bad_next, 0);
            CHECK_EQ(bad_unroll, 0);
            CHECK(rows[0] >= 50);
            CHECK(rows[1] >= 50);
            CHECK(ghost_moved >= 100); // rolling s' by s's position would be detected
            // Every row's self plane is the 1 at (10, 14), in s and s'.
            const int64_t N = jb.obs.planes.size(0);
            CHECK(torch::equal(jb.obs.planes.select(1, 2).select(1, kEgoRow).select(1, kEgoCol),
                               torch::ones({N})));
            CHECK(
                torch::equal(jb.next_obs.planes.select(1, 2).select(1, kEgoRow).select(1, kEgoCol),
                             torch::ones({N})));
        }
    }
    // Single-maze form == one-maze list, egocentric.
    Replay r1(400, 2);
    fill_episodes({&w}, r1, 400, H, 9);
    std::vector<int64_t> all;
    for (int64_t i = 0; i < r1.size(); i++)
        all.push_back(i);
    const JointBatch s1 = build_batch(w, r1, all, H, NStep{3, 0.99, 0.0, true, true});
    const JointBatch s2 =
        build_batch(std::vector<const Maze*>{&w}, r1, all, H, NStep{3, 0.99, 0.0, true, true});
    CHECK(torch::equal(s1.obs.planes, s2.obs.planes));
    CHECK(torch::equal(s1.next_obs.planes, s2.next_obs.planes));
    // Both calls above take the single-maze encode_batch branch, so also check the single-map
    // path's rows directly: s rows by s's ghost cell, s' (s_{t+m}) rows by that state's ghost
    // cell, and against a batch forced through encode_rows (a two-maze list, same maze twice).
    {
        int bad_obs = 0, bad_next = 0, moved = 0;
        for (int64_t i = 0; i < r1.size(); i++) {
            const int64_t last = (i + s1.steps[i].item<int64_t>() - 1) % r1.capacity();
            const State s0 = r1.state(i), sn = r1.next_state(last);
            if (!rows_match(s1.obs, i * 2, w, s0, H, true, true)) bad_obs++;
            if (!rows_match(s1.next_obs, i * 2, w, sn, H, true, true)) bad_next++;
            for (int slot = 0; slot < 2; slot++)
                if (s0.ghost[slot] != sn.ghost[slot]) moved++;
        }
        CHECK_EQ(bad_obs, 0);
        CHECK_EQ(bad_next, 0);
        CHECK(moved >= 100);
        const JointBatch s3 = build_batch(std::vector<const Maze*>{&w, &w}, r1, all, H,
                                          NStep{3, 0.99, 0.0, true, true});
        CHECK(torch::equal(s1.obs.planes, s3.obs.planes));
        CHECK(torch::equal(s1.next_obs.planes, s3.next_obs.planes));
        CHECK(torch::equal(s1.obs.ctx, s3.obs.ctx));
        CHECK(torch::equal(s1.next_obs.legal, s3.next_obs.legal));
    }

    // The learner's options carry the setting; a learner refuses a batch of the other setting.
    Learner le(make_cfg(Arm::VDN, 2, H, true, true, 1));
    Learner la(make_cfg(Arm::VDN, 2, H, true, false, 1));
    CHECK(le.nstep_options().egocentric);
    CHECK(!la.nstep_options().egocentric);
    const JointBatch sa = build_batch(w, r1, all, H, NStep{3, 0.99, 0.0, true});
    CHECK(throws_as<std::invalid_argument>([&] { la.update(s1); }));
    CHECK(throws_as<std::invalid_argument>([&] { le.update(sa); }));
    le.update(s1);
    la.update(sa);
    CHECK_EQ(le.updates(), int64_t{1});
    CHECK_EQ(la.updates(), int64_t{1});
}

// ---------------------------------------------------------------------------------------------
// (4) Snapshots and untrained specs

PM_TEST(rl_ego_snapshot_round_trip) {
    const int H = 100;
    const Maze a = Maze::load(test::data_path("maps/loops_a.txt"));
    const Maze w = Maze::load(test::data_path("maps/e3/train/open_nb_s1001.txt"));
    const std::string dir = ego_tmp_dir("snap");
    for (bool dist : {false, true}) {
        for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
            const int k = 2;
            Replay r(600, k);
            fill_episodes({&a}, r, 600, H, 2);
            Learner l(make_cfg(arm, k, H, dist, true, 7));
            CHECK_EQ(l.obs_planes(), obs_planes(dist));
            CHECK_EQ(l.parameters_per_network(), net_parameters(dist));
            for (int u = 0; u < 3; u++) {
                Stream st(stream_key("replay-sample", 7, static_cast<uint64_t>(u)));
                l.update(a, r, r.sample(32, st));
            }
            const std::string path =
                dir + "/snap_" + arm_name(arm) + (dist ? "_dist" : "") + "_ego.pt";
            SnapshotMeta meta;
            meta.joint_step = 99;
            meta.extra = "H=" + std::to_string(H) + "\nobs_egocentric=1\n";
            l.save_snapshot(path, meta);

            const SnapshotMeta rm = read_snapshot_meta(path);
            CHECK_EQ(rm.obs_spec, std::string(dist ? kObsSpecVersionDistEgo : kObsSpecVersionEgo));
            CHECK_EQ(rm.net_shape, std::string(net_shape(dist))); // network unchanged
            CHECK(snapshot_obs_egocentric(rm));
            CHECK_EQ(snapshot_obs_dist_plane(rm), dist);

            // pm_eval's path.
            auto pol = make_eval_policy("snapshot:" + path, k, H, 1);
            Learner& back = learner_of(*pol);
            CHECK(back.config().obs_egocentric);
            CHECK_EQ(back.config().obs_dist_plane, dist);
            for (int n = 0; n < l.num_networks(); n++)
                CHECK(same_params(*l.online(n), *back.online(n)));
            // The same weights read the allocentric encoding differently: Q differs.
            Learner allo(make_cfg(arm, k, H, dist, false, 7));
            for (int n = 0; n < l.num_networks(); n++)
                copy_parameters(*l.online(n), *allo.online(n));
            int differ = 0;
            for (int64_t i = 0; i < r.size(); i += 37) {
                const State s = r.state(i);
                CHECK(l.q_values(a, s) == back.q_values(a, s));
                if (l.q_values(a, s) != allo.q_values(a, s)) differ++;
                int out1[4], out2[4];
                Stream s1(stream_key("t", 0, static_cast<uint64_t>(i)));
                Stream s2(stream_key("t", 0, static_cast<uint64_t>(i)));
                LearnedEvalPolicy direct(l, "x", "-");
                std::vector<float> q1, q2;
                direct.act(a, s, 0.0, s1, out1, &q1);
                pol->act(a, s, 0.0, s2, out2, &q2);
                CHECK(q1 == q2);
                CHECK(out1[0] == out2[0] && out1[1] == out2[1]);
            }
            CHECK(differ > 0);
            Stream sw(stream_key("t", 1, 0));
            const State sw0 = sample_start(w, k, sw);
            CHECK(l.q_values(w, sw0) == back.q_values(w, sw0));

            // Mismatches are refused (and leave the learner unchanged): the allocentric learner of
            // the same plane count, and the egocentric learner of the other plane count.
            Learner l_allo(make_cfg(arm, k, H, dist, false, 7));
            Learner l_allo_ref(make_cfg(arm, k, H, dist, false, 7));
            CHECK(throws_as<std::runtime_error>([&] { l_allo.load_snapshot(path); }));
            CHECK(same_params(*l_allo.online(0), *l_allo_ref.online(0)));
            Learner l_other(make_cfg(arm, k, H, !dist, true, 7));
            CHECK(throws_as<std::runtime_error>([&] { l_other.load_snapshot(path); }));
            // And an egocentric learner refuses the allocentric snapshot of the same weights.
            const std::string apath =
                dir + "/allo_" + arm_name(arm) + (dist ? "_dist" : "") + ".pt";
            allo.save_snapshot(apath, meta);
            CHECK_EQ(read_snapshot_meta(apath).obs_spec, std::string(obs_spec_version(dist)));
            Learner l_ego(make_cfg(arm, k, H, dist, true, 7));
            CHECK(throws_as<std::runtime_error>([&] { l_ego.load_snapshot(apath); }));
            auto apol = make_eval_policy("snapshot:" + apath, k, H, 1);
            CHECK(!learner_of(*apol).config().obs_egocentric);
        }
    }
}

PM_TEST(rl_ego_old_fixture_loads) {
    // The 6-plane snapshot written by the pre-distance-plane code (commit ab580f3): still loads
    // through pm_eval's path as allocentric with identical Q-values; an egocentric learner refuses
    // it.
    const int k = 2, H = 100;
    const std::string path = test::data_path("tests/data/snap6_ab580f3_vdn_k2.pt");
    const SnapshotMeta meta = read_snapshot_meta(path);
    CHECK_EQ(meta.obs_spec, std::string(kObsSpecVersion));
    CHECK(!snapshot_obs_egocentric(meta));
    CHECK(!snapshot_obs_dist_plane(meta));
    auto pol = make_eval_policy("snapshot:" + path, k, H, 1);
    Learner& back = learner_of(*pol);
    CHECK(!back.config().obs_egocentric);
    CHECK(!back.config().obs_dist_plane);
    const Maze maps[2] = {Maze::load(test::data_path("maps/loops_a.txt")),
                          Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"))};
    std::ifstream in(test::data_path("tests/data/snap6_ab580f3_vdn_k2.q.txt"));
    CHECK(in.good());
    std::string line;
    int rows = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        int mi = -1, i = -1, slot = -1;
        std::string hex[4];
        ls >> mi >> i >> slot >> hex[0] >> hex[1] >> hex[2] >> hex[3];
        CHECK(!ls.fail());
        if (ls.fail() || mi < 0 || mi >= 2 || slot < 0 || slot >= k) continue;
        Stream st(stream_key("snap6-fixture", static_cast<uint64_t>(mi), static_cast<uint64_t>(i)));
        const State s = sample_start(maps[mi], k, st);
        const auto q = back.q_values(maps[mi], s);
        for (int a = 0; a < 4; a++)
            CHECK_EQ(q[slot][a], std::strtof(hex[a].c_str(), nullptr));
        rows++;
    }
    CHECK_EQ(rows, 2 * 6 * k);
    LearnerConfig c;
    c.arm = Arm::VDN;
    c.k = k;
    c.H = H;
    c.seed = 11;
    c.threads = 1;
    c.obs_egocentric = true;
    Learner le(c);
    CHECK(throws_as<std::runtime_error>([&] { le.load_snapshot(path); }));
}

PM_TEST(rl_ego_untrained_specs) {
    const int k = 2, H = 100;
    struct Case {
        const char* spec;
        Arm arm;
        uint64_t seed;
        bool dist, ego;
        const char* name;
    };
    const Case cases[] = {
        {"untrained:vdn", Arm::VDN, 0, false, false, "untrained:vdn:0"},
        {"untrained:vdn:dist", Arm::VDN, 0, true, false, "untrained:vdn:0:dist"},
        {"untrained:vdn:ego", Arm::VDN, 0, false, true, "untrained:vdn:0:ego"},
        {"untrained:shared:3:ego", Arm::Shared, 3, false, true, "untrained:shared:3:ego"},
        {"untrained:shared:dist:ego", Arm::Shared, 0, true, true, "untrained:shared:0:dist:ego"},
        {"untrained:independent:2:ego:dist", Arm::Independent, 2, true, true,
         "untrained:independent:2:dist:ego"},
        {"untrained:independent:5:dist", Arm::Independent, 5, true, false,
         "untrained:independent:5:dist"},
    };
    const Maze a = Maze::load(test::data_path("maps/loops_a.txt"));
    Stream st(stream_key("ego-untrained", 0, 0));
    const State s = sample_start(a, k, st);
    for (const Case& c : cases) {
        auto pol = make_eval_policy(c.spec, k, H, 1);
        CHECK_EQ(pol->name(), std::string(c.name));
        Learner& got = learner_of(*pol);
        CHECK_EQ(got.config().obs_dist_plane, c.dist);
        CHECK_EQ(got.config().obs_egocentric, c.ego);
        CHECK(got.arm() == c.arm);
        Learner want(make_cfg(c.arm, k, H, c.dist, c.ego, c.seed));
        for (int n = 0; n < want.num_networks(); n++)
            CHECK(same_params(*want.online(n), *got.online(n)));
        CHECK(want.q_values(a, s) == got.q_values(a, s));
    }
    for (const char* bad : {"untrained:vdn:ego:ego", "untrained:ego", "untrained:vdn:ego:3",
                            "untrained:vdn:1:dist:ego:dist", "untrained:dist:ego",
                            "untrained:vdn:dist:3", "untrained:vdn:egocentric"})
        CHECK(throws_as<std::exception>([&] { make_eval_policy(bad, k, H, 1); }));
}

// ---------------------------------------------------------------------------------------------
// (5) Configuration and short runs

PM_TEST(rl_ego_config_parsing) {
    const TrainConfig def;
    CHECK(!def.obs_egocentric);
    const TrainConfig e3 =
        train_config_from(load_key_values(test::data_path("configs/e3_template.cfg")));
    CHECK(!e3.obs_egocentric);
    // Off: the canonical text does not mention the key (unchanged run.txt).
    CHECK(train_config_text(e3).find("obs_egocentric") == std::string::npos);
    CHECK(train_config_text(def).find("obs_egocentric") == std::string::npos);
    for (const char* on : {"obs_egocentric=1\n", "obs_egocentric=true\n", "obs_egocentric=yes\n"})
        CHECK(train_config_from(parse_key_values(on)).obs_egocentric);
    for (const char* off :
         {"obs_egocentric=0\n", "obs_egocentric=false\n", "obs_egocentric=no\n"}) {
        const TrainConfig c = train_config_from(parse_key_values(off));
        CHECK(!c.obs_egocentric);
        CHECK_EQ(train_config_text(c), train_config_text(def));
    }
    for (const char* bad : {"obs_egocentric=2\n", "obs_egocentric=\n", "obs_egocentric=on\n",
                            "obs_egocentric=ego\n", "obs_ego=1\n"})
        CHECK(throws_as<std::invalid_argument>([&] { train_config_from(parse_key_values(bad)); }));
    const TrainConfig on =
        train_config_from(parse_key_values("obs_egocentric=1\nobs_dist_plane=1\n"));
    CHECK(on.obs_egocentric && on.obs_dist_plane);
    const std::string t1 = train_config_text(on);
    CHECK(t1.find("\nobs_egocentric=1\n") != std::string::npos);
    CHECK_EQ(train_config_text(train_config_from(parse_key_values(t1))), t1);

    const ImitateConfig i0 = imitate_config_from(KeyValues{});
    CHECK(!i0.obs_egocentric);
    CHECK(imitate_config_text(i0).find("obs_egocentric") == std::string::npos);
    const ImitateConfig i1 = imitate_config_from(parse_key_values("obs_egocentric=1\n"));
    CHECK(i1.obs_egocentric);
    CHECK(imitate_config_text(i1).find("\nobs_egocentric=1\n") != std::string::npos);
    CHECK(throws_as<std::invalid_argument>(
        [&] { imitate_config_from(parse_key_values("obs_egocentric=2\n")); }));
}

PM_TEST(rl_ego_train_short_multimap_run) {
    // Two training maps (bordered + borderless), P3 opponents, egocentric with the distance plane.
    const std::string dir = ego_tmp_dir("train");
    write_text(dir + "/maps.txt", "maps/e3/train/rooms_b_s1001.txt\n"
                                  "maps/e3/train/maze_nb_s1001.txt\n");
    KeyValues kv = load_key_values(test::data_path("configs/smoke.cfg"));
    apply_overrides(kv, {"out_dir=" + dir + "/run", "maps_file=" + dir + "/maps.txt", "opponent=P3",
                         "opponent_mix=P3:1", "steps=1500", "warmup=500", "val_every=1500",
                         "val_limit=20", "exclude_starts=", "obs_dist_plane=1", "obs_egocentric=1",
                         "arm=shared"});
    const TrainConfig cfg = train_config_from(kv);
    const Maze ma = Maze::load(test::data_path("maps/e3/train/rooms_b_s1001.txt"));
    const Maze mb = Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"));
    const std::vector<const Maze*> expect = {&ma, &mb};
    int64_t batches = 0, bad_flag = 0, bad_rows = 0;
    TrainHooks hooks;
    hooks.on_batch = [&](const Replay& rp, const std::vector<int64_t>& idx, const JointBatch& jb,
                         const std::vector<const Maze*>&) {
        batches++;
        if (!jb.egocentric || jb.obs.planes.size(1) != 7) bad_flag++;
        for (size_t b = 0; b < idx.size(); b += 7) {
            const ReplayEntry& e = rp.at(idx[b]);
            if (!rows_match(jb.obs, static_cast<int64_t>(b) * 2, *expect[e.map], rp.state(idx[b]),
                            cfg.H, true, true))
                bad_rows++;
        }
    };
    const TrainResult r = train(cfg, kRoot, false, false, &hooks);
    CHECK_EQ(r.status, std::string("OK"));
    CHECK(batches > 0);
    CHECK_EQ(bad_flag, int64_t{0});
    CHECK_EQ(bad_rows, int64_t{0});
    const std::string run = read_file(dir + "/run/run.txt");
    CHECK(run.find("\nobs_egocentric=1\n") != std::string::npos);
    CHECK(run.find(std::string("observation=") + kObsSpecVersionDistEgo) != std::string::npos);
    CHECK(run.find("parameters_per_network=88357") != std::string::npos);
    const std::string snap = dir + "/run/snap_1500.pt";
    REQUIRE(fs::exists(snap));
    const SnapshotMeta meta = read_snapshot_meta(snap);
    CHECK_EQ(meta.obs_spec, std::string(kObsSpecVersionDistEgo));
    CHECK(meta.extra.find("obs_egocentric=1\n") != std::string::npos);
    auto pol = make_eval_policy("snapshot:" + snap, 2, cfg.H, 1);
    CHECK(learner_of(*pol).config().obs_egocentric);
    CHECK(learner_of(*pol).config().obs_dist_plane);
}

PM_TEST(rl_ego_imitation_run) {
    // run_imitation with the egocentric observation (with and without the distance plane) on a
    // tiny maze with exact P1 labels for H = 10: both encode_batch calls (training and held-out
    // batches, seen through ImitateHooks::on_batch and compared row by row with encode(..., ego)),
    // the learner and the snapshot follow obs_egocentric, and pm_eval's loader rebuilds the
    // matching encoder.
    const std::string dir = ego_tmp_dir("imitate");
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 1; c <= 8; c++) {
        g[1][c] = '.';
        g[6][c] = '.';
    }
    for (int r = 2; r <= 5; r++) {
        g[r][1] = '.';
        g[r][8] = '.';
        g[r][5] = '.';
    }
    g[7][3] = '.';
    std::string text;
    for (const auto& row : g)
        text += row + "\n";
    const std::string map_path = dir + "/tiny_imitate_ego.txt";
    write_text(map_path, text);
    const Maze m = Maze::load(map_path);

    const int H = 10;
    StartSet val;
    val.map_name = m.name();
    val.map_sha256 = m.file_sha256();
    val.k = 2;
    val.purpose = "test";
    for (int i = 0; i < 6; i++) {
        Stream st(stream_key("ego-imitate-val", 0, static_cast<uint64_t>(i)));
        val.ids.push_back(i);
        val.starts.push_back(sample_start(m, 2, st));
    }
    const std::string val_path = dir + "/val.txt";
    val.save(val_path, m);

    const PacmanModel pac = make_pacman_model("P1", m, nullptr);
    ExactOptions opt;
    opt.H = H;
    opt.threads = 1;
    DiscOptions d;
    d.gamma = 0.99;
    d.out_path = dir + "/labels.bin";
    d.pacman_spec = "P1";
    d.p5_hash = "-";
    solve_discounted(m, pac, opt, d);

    for (bool dist : {false, true}) {
        ImitateConfig c;
        c.map = map_path;
        c.opponent = "P1";
        c.H = H;
        c.gamma = 0.99;
        c.seed = 3;
        c.starts = 40;
        c.holdout_every = 5;
        c.epochs = 2;
        c.batch = 16;
        c.threads = 1;
        c.val_file = val_path;
        c.exclude_starts = "";
        c.out_dir = dir + (dist ? "/out_dist_ego" : "/out_ego");
        c.obs_dist_plane = dist;
        c.obs_egocentric = true;
        // Every row of every batch is the egocentric encoding of its own state; the allocentric
        // encoding differs for every state here (the ghosts are never at (10, 14) on this maze),
        // so dropping the flag from either encode_batch call is detected.
        int64_t batches[2] = {0, 0}, states[2] = {0, 0}, bad = 0, allo_same = 0;
        ImitateHooks hooks;
        hooks.on_batch = [&](bool heldout, const State* st, int64_t cnt, const ObsBatch& ob) {
            batches[heldout]++;
            states[heldout] += cnt;
            if (ob.planes.size(0) != cnt * 2) bad++;
            for (int64_t b = 0; b < cnt; b++) {
                if (!rows_match(ob, b * 2, m, st[b], H, dist, true)) bad++;
                if (rows_match(ob, b * 2, m, st[b], H, dist, false)) allo_same++;
            }
        };
        const ImitateResult res = run_imitation(c, d.out_path, kRoot, false, &hooks);
        CHECK_EQ(static_cast<int>(res.epochs.size()), 1 + c.epochs);
        for (const ImitateEpoch& e : res.epochs)
            CHECK(std::isfinite(e.train_loss) && std::isfinite(e.heldout_loss));
        CHECK(batches[0] > 0);
        CHECK(batches[1] > 0);
        CHECK_EQ(states[0], res.train_states * c.epochs);
        CHECK_EQ(states[1], res.heldout_states * (1 + c.epochs));
        CHECK_EQ(bad, int64_t{0});
        CHECK_EQ(allo_same, int64_t{0});
        const std::string snap = c.out_dir + "/imitation.pt";
        const SnapshotMeta meta = read_snapshot_meta(snap);
        CHECK_EQ(meta.obs_spec, std::string(dist ? kObsSpecVersionDistEgo : kObsSpecVersionEgo));
        CHECK(meta.extra.find("obs_egocentric=1\n") != std::string::npos);
        CHECK(read_file(c.out_dir + "/imitate.txt").find("obs_egocentric=1") != std::string::npos);
        auto pol = make_eval_policy("snapshot:" + snap, 2, H, 1);
        CHECK(learner_of(*pol).config().obs_egocentric);
        CHECK_EQ(learner_of(*pol).config().obs_dist_plane, dist);
    }
}

// ---------------------------------------------------------------------------------------------
// (6) Translation invariance on the torus

PM_TEST(rl_ego_translation_invariance) {
    // A borderless map shifted by (a, b) on the torus, with every position shifted by the same
    // offset, has the identical egocentric observation (all planes, with the distance plane, for
    // every slot), while the allocentric observation changes.
    const int H = 100;
    const Maze bases[3] = {test::wrap::tiny_wrap_maze(), test::wrap::grid_wrap_maze(),
                           Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"))};
    const int offsets[][2] = {{0, 1}, {1, 0}, {7, 11}, {19, 28}, {10, 14}, {3, 25}};
    int compared = 0, bad = 0, allo_differs = 0;
    for (const Maze& m : bases) {
        REQUIRE(m.wraps());
        const auto g = grid_of(m);
        for (const auto& off : offsets) {
            const int a = off[0], b = off[1];
            const Maze ms = test::wrap::maze_from_grid(shift_grid(g, a, b), "shifted");
            REQUIRE(ms.n() == m.n());
            REQUIRE(ms.diameter() == m.diameter());
            auto move = [&](int cell) {
                return ms.cell_of(mod(m.row(cell) + a, 20), mod(m.col(cell) + b, 29));
            };
            for (int k : {1, 2, 3}) {
                for (uint64_t i = 0; i < 6; i++) {
                    Stream st(stream_key("ego-invariance", static_cast<uint64_t>(k), i));
                    const State s = sample_start(m, k, st);
                    State t = s;
                    t.pac = move(s.pac);
                    for (int j = 0; j < k; j++)
                        t.ghost[j] = move(s.ghost[j]);
                    REQUIRE(t.pac >= 0);
                    for (int slot = 0; slot < k; slot++) {
                        const Enc e1 = enc(m, s, slot, H, true, true);
                        const Enc e2 = enc(ms, t, slot, H, true, true);
                        if (e1.planes != e2.planes || e1.ctx != e2.ctx) bad++;
                        bool l1[4], l2[4];
                        legal_mask(m, s, slot, l1);
                        legal_mask(ms, t, slot, l2);
                        for (int d = 0; d < 4; d++)
                            if (l1[d] != l2[d]) bad++;
                        if (enc(m, s, slot, H, true, false).planes !=
                            enc(ms, t, slot, H, true, false).planes)
                            allo_differs++;
                        compared++;
                    }
                    // Batch encoders as well.
                    const ObsBatch b1 = encode_batch(m, &s, 1, H, true, true);
                    const ObsBatch b2 = encode_batch(ms, &t, 1, H, true, true);
                    if (!torch::equal(b1.planes, b2.planes)) bad++;
                }
            }
        }
    }
    CHECK_EQ(bad, 0);
    CHECK_EQ(compared, 3 * 6 * (1 + 2 + 3) * 6);
    CHECK_EQ(allo_differs, compared);
}
