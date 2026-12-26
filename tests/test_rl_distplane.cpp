// Distance-to-Pac-Man observation plane (obs.hpp channel 6; trainer key obs_dist_plane):
//   (1) plane values on a bordered corridor, a wrap-around ring (the cell across the wrap edge is
//       at distance 1 -> 1/D), a torus corner and a large borderless grid; the 7-plane encoders
//       (encode, encode_batch, encode_batch_slot) agree and their first 6 planes are the 6-plane
//       encoding;
//   (2) multi-map batches (bordered + borderless) encode every row's s and s' plane with the
//       entry's own maze, and the single-maze form equals the one-maze list;
//   (3) a 7-plane snapshot round-trips through the evaluator's loader (pm_eval snapshot:PATH)
//       with identical Q-values, settings are not mixed (6 vs 7 planes refused);
//   (4) a 6-plane snapshot (the format of every snapshot written before the plane existed) still
//       loads through the same path; untrained:<arm>[:<seed>][:dist] specs;
//   (5) config parsing (trainer and imitation), and a short multi-map training run with the plane.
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

std::string dp_tmp_dir(const std::string& name) {
    const fs::path d = fs::temp_directory_path() / "pm_test_rl_distplane" / name;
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

// Bordered corridor: row 1, columns 1..len free (diameter len - 1).
Maze corridor_maze(int len) {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 1; c <= len; c++)
        g[1][static_cast<size_t>(c)] = '0';
    g[1][1] = 'p';
    return test::wrap::maze_from_grid(g, "corridor");
}

// Borderless ring: row 1 spans the full width, joined by the horizontal wrap edge (1,0)-(1,28):
// 29 cells, diameter 14.
Maze ring_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 0; c < Maze::kCols; c++)
        g[1][static_cast<size_t>(c)] = '0';
    g[1][0] = 'p';
    return test::wrap::maze_from_grid(g, "ring");
}

// The plane as specified: dist(x, pac) / max(1, diameter) on component cells, 1 elsewhere.
std::vector<float> reference_plane(const Maze& m, int pac) {
    std::vector<float> p(kObsPlaneCells);
    const float D = static_cast<float>(std::max(1, m.diameter()));
    for (int r = 0; r < kObsRows; r++)
        for (int c = 0; c < kObsCols; c++) {
            const int x = m.cell_of(r, c);
            p[static_cast<size_t>(r * kObsCols + c)] =
                x < 0 ? 1.0f : static_cast<float>(m.dist(x, pac)) / D;
        }
    return p;
}

float plane_at(const std::vector<float>& p, int r, int c) {
    return p[static_cast<size_t>(r * kObsCols + c)];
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
        Stream st(stream_key("test-rl-distplane", seed, e));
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

// True if rows [row0, row0 + k) of `ob` equal encode(..., dist_plane = true) of s on m.
bool rows_match7(const ObsBatch& ob, int64_t row0, const Maze& m, const State& s, int H) {
    const int size = obs_plane_size(true);
    std::vector<float> planes(static_cast<size_t>(size)), ctx(kObsCtx);
    const float* P = ob.planes.data_ptr<float>();
    const float* C = ob.ctx.data_ptr<float>();
    for (int slot = 0; slot < s.k; slot++) {
        const int64_t row = row0 + slot;
        encode(m, s, slot, H, planes.data(), ctx.data(), true);
        if (std::memcmp(planes.data(), P + row * size, sizeof(float) * size)) return false;
        if (std::memcmp(ctx.data(), C + row * kObsCtx, sizeof(float) * kObsCtx)) return false;
    }
    return true;
}

LearnerConfig make_cfg(Arm arm, int k, int H, bool dist, uint64_t seed) {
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
// (1) Plane values

PM_TEST(rl_distplane_values_bordered_and_wrap) {
    std::vector<float> p(kObsPlaneCells, -7.0f);

    // Bordered corridor of 10 cells: D = 9; Pac-Man at the left end.
    const Maze cor = corridor_maze(10);
    REQUIRE(cor.diameter() == 9);
    REQUIRE(!cor.wraps());
    encode_dist_plane(cor, cor.cell_of(1, 1), p.data());
    for (int c = 1; c <= 10; c++)
        CHECK_EQ(plane_at(p, 1, c), static_cast<float>(c - 1) / 9.0f);
    CHECK_EQ(plane_at(p, 1, 1), 0.0f);
    CHECK_EQ(plane_at(p, 1, 10), 1.0f);
    CHECK_EQ(plane_at(p, 0, 0), 1.0f);  // wall (border)
    CHECK_EQ(plane_at(p, 1, 0), 1.0f);  // wall next to Pac-Man: no wrap on a bordered map
    CHECK_EQ(plane_at(p, 1, 11), 1.0f); // wall
    CHECK_EQ(plane_at(p, 19, 28), 1.0f);
    // Pac-Man in the middle.
    encode_dist_plane(cor, cor.cell_of(1, 5), p.data());
    CHECK_EQ(plane_at(p, 1, 1), 4.0f / 9.0f);
    CHECK_EQ(plane_at(p, 1, 10), 5.0f / 9.0f);

    // Ring with a horizontal wrap edge: D = 14. Pac-Man at (1, 0): the cell (1, 28) across the
    // wrap edge is at distance 1, i.e. 1/D (the raw wall plane shows it 28 columns away).
    const Maze ring = ring_maze();
    REQUIRE(ring.diameter() == 14);
    REQUIRE(ring.wraps_horizontal());
    encode_dist_plane(ring, ring.cell_of(1, 0), p.data());
    CHECK_EQ(plane_at(p, 1, 0), 0.0f);
    CHECK_EQ(plane_at(p, 1, 28), 1.0f / 14.0f);
    CHECK_EQ(plane_at(p, 1, 1), 1.0f / 14.0f);
    CHECK_EQ(plane_at(p, 1, 27), 2.0f / 14.0f);
    CHECK_EQ(plane_at(p, 1, 14), 1.0f);
    CHECK_EQ(plane_at(p, 1, 15), 1.0f);
    CHECK_EQ(plane_at(p, 0, 0), 1.0f);
    CHECK_EQ(plane_at(p, 2, 28), 1.0f);

    // Torus corner (horizontal and vertical wrap): (19, 0) is one step above (0, 0) across the
    // vertical wrap edge, (0, 28) one step left across the horizontal one.
    const Maze tw = test::wrap::tiny_wrap_maze();
    REQUIRE(tw.wraps_vertical() && tw.wraps_horizontal());
    const int D = tw.diameter();
    REQUIRE(D >= 2);
    encode_dist_plane(tw, tw.cell_of(0, 0), p.data());
    CHECK_EQ(plane_at(p, 0, 0), 0.0f);
    CHECK_EQ(plane_at(p, 19, 0), 1.0f / static_cast<float>(D));
    CHECK_EQ(plane_at(p, 0, 28), 1.0f / static_cast<float>(D));
    CHECK_EQ(plane_at(p, 18, 0), 2.0f / static_cast<float>(D));
    CHECK_EQ(plane_at(p, 10, 10), 1.0f); // wall

    // Every cell of every test map equals the reference formula; values lie in [0, 1]; the
    // maximum 1.0 on reachable cells is attained exactly at distance D.
    const Maze loops = Maze::load(test::data_path("maps/loops_a.txt"));
    const Maze nb = Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"));
    const Maze grid = test::wrap::grid_wrap_maze();
    for (const Maze* m : {&cor, &ring, &tw, &loops, &nb, &grid}) {
        for (int pac = 0; pac < m->n(); pac += std::max(1, m->n() / 17)) {
            encode_dist_plane(*m, pac, p.data());
            const std::vector<float> want = reference_plane(*m, pac);
            CHECK(std::memcmp(p.data(), want.data(), sizeof(float) * kObsPlaneCells) == 0);
            for (float v : p)
                CHECK(v >= 0.0f && v <= 1.0f);
            for (int r = 0; r < kObsRows; r++)
                for (int c = 0; c < kObsCols; c++)
                    if (m->wall(r, c)) CHECK_EQ(plane_at(p, r, c), 1.0f);
        }
    }
    CHECK(nb.wraps());
}

PM_TEST(rl_distplane_encoders_agree) {
    const int H = 100;
    const Maze nb = Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"));
    const Maze loops = Maze::load(test::data_path("maps/loops_a.txt"));
    for (const Maze* m : {&loops, &nb}) {
        Stream st(stream_key("test-distplane-enc", 0, 0));
        std::vector<State> states;
        for (int i = 0; i < 9; i++) {
            State s = sample_start(*m, 2, st);
            s.t = i * 7;
            states.push_back(s);
        }
        const int k = 2;
        const ObsBatch b7 = encode_batch(*m, states, H, true);
        const ObsBatch b6 = encode_batch(*m, states, H);
        const ObsBatch b6f = encode_batch(*m, states, H, false);
        CHECK_EQ(b7.planes.size(1), int64_t{7});
        CHECK_EQ(b6.planes.size(1), int64_t{6});
        // The first 6 planes, ctx and legal of the 7-plane batch are the 6-plane batch.
        CHECK(torch::equal(b7.planes.narrow(1, 0, 6), b6.planes));
        CHECK(torch::equal(b6.planes, b6f.planes));
        CHECK(torch::equal(b7.ctx, b6.ctx));
        CHECK(torch::equal(b7.legal, b6.legal));
        for (int64_t i = 0; i < static_cast<int64_t>(states.size()); i++) {
            CHECK(rows_match7(b7, i * k, *m, states[static_cast<size_t>(i)], H));
            const std::vector<float> want = reference_plane(*m, states[static_cast<size_t>(i)].pac);
            for (int slot = 0; slot < k; slot++) {
                const auto pl = b7.planes[i * k + slot][6].contiguous();
                CHECK(std::memcmp(pl.data_ptr<float>(), want.data(),
                                  sizeof(float) * kObsPlaneCells) == 0);
            }
        }
        for (int slot = 0; slot < k; slot++) {
            const ObsBatch one = encode_batch_slot(*m, states.data(), 9, slot, H, true);
            const ObsBatch sel = select_slot(b7, k, slot);
            CHECK(torch::equal(one.planes, sel.planes));
            CHECK(torch::equal(one.ctx, sel.ctx));
            CHECK(torch::equal(one.legal, sel.legal));
        }
        // encode() with the plane overwrites all 7 planes; its first 6 equal the 6-plane encode.
        std::vector<float> p7(static_cast<size_t>(obs_plane_size(true)), -3.0f), c7(kObsCtx);
        std::vector<float> p6(kObsPlaneSize, -3.0f), c6(kObsCtx);
        encode(*m, states[0], 1, H, p7.data(), c7.data(), true);
        encode(*m, states[0], 1, H, p6.data(), c6.data());
        CHECK(std::memcmp(p7.data(), p6.data(), sizeof(float) * kObsPlaneSize) == 0);
        CHECK(c7 == c6);
        for (float v : p7)
            CHECK(v >= 0.0f && v <= 1.0f);
    }
    CHECK_EQ(obs_planes(false), 6);
    CHECK_EQ(obs_planes(true), 7);
    CHECK_EQ(obs_plane_size(true), 7 * 580);
}

// ---------------------------------------------------------------------------------------------
// (2) Multi-map batches

PM_TEST(rl_distplane_multimap_batch_rows) {
    const int H = 100;
    // A bordered map and a borderless (wrap) map of the E3 training set.
    const Maze a = Maze::load(test::data_path("maps/e3/train/rooms_b_s1001.txt"));
    const Maze w = Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"));
    REQUIRE(!a.wraps());
    REQUIRE(w.wraps());
    const std::vector<const Maze*> mazes = {&a, &w};
    Replay r(3000, 2);
    fill_episodes(mazes, r, 3000, H, 4);
    std::vector<int64_t> idx;
    Stream st(stream_key("replay-sample", 4, 0));
    idx = r.sample(256, st);
    for (int n : {1, 3}) {
        const JointBatch jb = build_batch(mazes, r, idx, H, NStep{n, 0.99, 0.0, true});
        const JointBatch j6 = build_batch(mazes, r, idx, H, NStep{n, 0.99});
        CHECK_EQ(jb.obs.planes.size(1), int64_t{7});
        CHECK_EQ(jb.next_obs.planes.size(1), int64_t{7});
        // Everything but the 7th plane is the 6-plane batch.
        CHECK(torch::equal(jb.obs.planes.narrow(1, 0, 6), j6.obs.planes));
        CHECK(torch::equal(jb.next_obs.planes.narrow(1, 0, 6), j6.next_obs.planes));
        CHECK(torch::equal(jb.reward, j6.reward));
        CHECK(torch::equal(jb.done, j6.done));
        CHECK(torch::equal(jb.actions, j6.actions));
        int rows[2] = {0, 0};
        int bad_obs = 0, bad_next = 0, discriminating = 0;
        for (size_t b = 0; b < idx.size(); b++) {
            const int64_t i = idx[b];
            const int mi = r.map_index(i);
            rows[mi]++;
            const Maze& m = *mazes[static_cast<size_t>(mi)];
            const Maze& other = *mazes[static_cast<size_t>(1 - mi)];
            int64_t last = i;
            if (n > 1) last = (i + jb.steps[static_cast<int64_t>(b)].item<int64_t>() - 1) %
                              r.capacity();
            if (!rows_match7(jb.obs, static_cast<int64_t>(b) * 2, m, r.state(i), H)) bad_obs++;
            if (!rows_match7(jb.next_obs, static_cast<int64_t>(b) * 2, m, r.next_state(last), H))
                bad_next++;
            // The plane of the other maze (when Pac-Man's cell id exists there) would differ:
            // the check above is sensitive to using the wrong map.
            const int pac = r.state(i).pac;
            if (pac < other.n()) {
                const auto mine = reference_plane(m, pac), theirs = reference_plane(other, pac);
                if (mine != theirs) discriminating++;
            }
        }
        CHECK_EQ(bad_obs, 0);
        CHECK_EQ(bad_next, 0);
        CHECK(rows[0] >= 50);
        CHECK(rows[1] >= 50);
        CHECK(discriminating >= 50);
    }
    // Single-maze form == one-maze list, with the plane.
    Replay r1(400, 2);
    fill_episodes({&w}, r1, 400, H, 9);
    std::vector<int64_t> all;
    for (int64_t i = 0; i < r1.size(); i++)
        all.push_back(i);
    const JointBatch s1 = build_batch(w, r1, all, H, NStep{3, 0.99, 0.0, true});
    const JointBatch s2 =
        build_batch(std::vector<const Maze*>{&w}, r1, all, H, NStep{3, 0.99, 0.0, true});
    CHECK(torch::equal(s1.obs.planes, s2.obs.planes));
    CHECK(torch::equal(s1.next_obs.planes, s2.next_obs.planes));
    for (int64_t i = 0; i < r1.size(); i += 13)
        CHECK(rows_match7(s1.obs, i * 2, w, r1.state(i), H));

    // A learner refuses a batch of the other plane count.
    Learner l6(make_cfg(Arm::VDN, 2, H, false, 1));
    Learner l7(make_cfg(Arm::VDN, 2, H, true, 1));
    CHECK_EQ(l7.nstep_options().dist_plane, true);
    CHECK_EQ(l6.nstep_options().dist_plane, false);
    CHECK(throws_as<std::invalid_argument>([&] { l6.update(s1); }));
    const JointBatch s6 = build_batch(w, r1, all, H, NStep{3, 0.99});
    CHECK(throws_as<std::invalid_argument>([&] { l7.update(s6); }));
    l7.update(s1);
    l6.update(s6);
    CHECK_EQ(l7.updates(), int64_t{1});
}

// ---------------------------------------------------------------------------------------------
// (3) 7-plane snapshot round trip through the evaluator's loader

PM_TEST(rl_distplane_snapshot_round_trip) {
    const int H = 100;
    const Maze a = Maze::load(test::data_path("maps/loops_a.txt"));
    const Maze w = Maze::load(test::data_path("maps/e3/train/open_nb_s1001.txt"));
    const std::string dir = dp_tmp_dir("snap7");
    for (Arm arm : {Arm::Independent, Arm::Shared, Arm::VDN}) {
        const int k = 2;
        Replay r(600, k);
        fill_episodes({&a}, r, 600, H, 2);
        Learner l(make_cfg(arm, k, H, true, 7));
        CHECK_EQ(l.obs_planes(), 7);
        CHECK_EQ(l.parameters_per_network(), kNetParametersDist);
        CHECK_EQ(l.online(0)->in_planes(), 7);
        for (int u = 0; u < 3; u++) {
            Stream st(stream_key("replay-sample", 7, static_cast<uint64_t>(u)));
            l.update(a, r, r.sample(32, st));
        }
        const std::string path = dir + "/snap_" + arm_name(arm) + ".pt";
        SnapshotMeta meta;
        meta.joint_step = 1234;
        meta.extra = "H=" + std::to_string(H) + "\nobs_dist_plane=1\n";
        l.save_snapshot(path, meta);

        const SnapshotMeta rm = read_snapshot_meta(path);
        CHECK_EQ(rm.obs_spec, std::string(kObsSpecVersionDist));
        CHECK_EQ(rm.net_shape, std::string(kNetShapeDist));
        CHECK(snapshot_obs_dist_plane(rm));

        // pm_eval's path: make_eval_policy reads the meta data and builds a 7-plane learner.
        auto pol = make_eval_policy("snapshot:" + path, k, H, 1);
        Learner& back = learner_of(*pol);
        CHECK(back.config().obs_dist_plane);
        CHECK_EQ(back.parameters_per_network(), kNetParametersDist);
        for (int n = 0; n < l.num_networks(); n++) {
            CHECK(same_params(*l.online(n), *back.online(n)));
            CHECK(same_params(*l.online(n), *back.target(n)));
        }
        for (int64_t i = 0; i < r.size(); i += 37) {
            const State s = r.state(i);
            CHECK(l.q_values(a, s) == back.q_values(a, s));
            // Through the policy interface as well (greedy, eps 0).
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
        // The 7-plane learner acts on another (wrap) map too.
        Stream sw(stream_key("t", 1, 0));
        const State sw0 = sample_start(w, k, sw);
        CHECK(l.q_values(w, sw0) == back.q_values(w, sw0));

        // A 6-plane learner refuses the 7-plane snapshot (and stays unchanged).
        Learner l6(make_cfg(arm, k, H, false, 7));
        Learner l6_ref(make_cfg(arm, k, H, false, 7));
        CHECK(throws_as<std::runtime_error>([&] { l6.load_snapshot(path); }));
        CHECK(same_params(*l6.online(0), *l6_ref.online(0)));
        // A snapshot with an unknown obs_spec is refused by the loader.
        std::vector<DuelingNet> nets;
        for (int n = 0; n < l.num_networks(); n++)
            nets.push_back(l.online(n));
        SnapshotMeta bad = rm;
        bad.obs_spec = "obs-v9 planes=8x20x29";
        write_snapshot(dir + "/bad.pt", bad, nets);
        CHECK(throws_as<std::runtime_error>(
            [&] { make_eval_policy("snapshot:" + dir + "/bad.pt", k, H, 1); }));
        // A 7-plane obs_spec with a 6-plane net shape is refused too.
        SnapshotMeta bad_net = rm;
        bad_net.net_shape = kNetShape;
        write_snapshot(dir + "/bad_net.pt", bad_net, nets);
        CHECK(throws_as<std::runtime_error>(
            [&] { make_eval_policy("snapshot:" + dir + "/bad_net.pt", k, H, 1); }));
    }
}

// ---------------------------------------------------------------------------------------------
// (4) 6-plane snapshots and untrained specs

PM_TEST(rl_distplane_six_plane_snapshot_loads) {
    // The exact strings of every snapshot written before the distance plane existed (E1, E3 runs);
    // they must never change, or those snapshots stop loading.
    CHECK_EQ(std::string(kObsSpecVersion),
             std::string("obs-v1 planes=6x20x29[walls,pac,self,others-by-slot-skip-self] "
                         "ctx=6[slot1hot4,k/4,(H-t)/H]"));
    CHECK_EQ(std::string(kNetShape),
             std::string("cnnlite-dueling-v1 in=6x20x29+6 conv3x3(6>16,s2,p1) "
                         "conv3x3(16>32,s2,p1) fc(1286>64) V(64>1) A(64>4) legal-mean"));
    CHECK_EQ(kNetParameters, int64_t{88213});
    CHECK_EQ(kNetParametersDist, int64_t{88357});
    DuelingNet n6, n7(7);
    CHECK_EQ(count_parameters(*n6), kNetParameters);
    CHECK_EQ(count_parameters(*n7), kNetParametersDist);
    CHECK_EQ(n6->conv1->weight.size(1), int64_t{6});
    CHECK_EQ(n7->conv1->weight.size(1), int64_t{7});
    CHECK(throws_as<std::invalid_argument>([] { DuelingNet bad(5); }));

    const int H = 100;
    const Maze a = Maze::load(test::data_path("maps/loops_a.txt"));
    const std::string dir = dp_tmp_dir("snap6");
    for (Arm arm : {Arm::Independent, Arm::VDN}) {
        const int k = 2;
        Replay r(400, k);
        fill_episodes({&a}, r, 400, H, 3);
        Learner l(make_cfg(arm, k, H, false, 11));
        Stream st(stream_key("replay-sample", 11, 0));
        l.update(a, r, r.sample(32, st));
        const std::string path = dir + "/snap_" + arm_name(arm) + ".pt";
        SnapshotMeta meta;
        meta.extra = "H=100\nmap=loops_a\n";
        l.save_snapshot(path, meta);
        const SnapshotMeta rm = read_snapshot_meta(path);
        CHECK_EQ(rm.obs_spec, std::string(kObsSpecVersion));
        CHECK_EQ(rm.net_shape, std::string(kNetShape));
        CHECK(!snapshot_obs_dist_plane(rm));
        auto pol = make_eval_policy("snapshot:" + path, k, H, 1);
        Learner& back = learner_of(*pol);
        CHECK(!back.config().obs_dist_plane);
        CHECK_EQ(back.parameters_per_network(), kNetParameters);
        for (int64_t i = 0; i < r.size(); i += 41)
            CHECK(l.q_values(a, r.state(i)) == back.q_values(a, r.state(i)));
        // A 7-plane learner refuses it.
        Learner l7(make_cfg(arm, k, H, true, 11));
        CHECK(throws_as<std::runtime_error>([&] { l7.load_snapshot(path); }));
    }

    // untrained:<arm>[:<seed>][:dist]
    const int k = 2;
    struct Case {
        const char* spec;
        Arm arm;
        uint64_t seed;
        bool dist;
        const char* name;
    };
    const Case cases[] = {
        {"untrained:vdn", Arm::VDN, 0, false, "untrained:vdn:0"},
        {"untrained:shared:4", Arm::Shared, 4, false, "untrained:shared:4"},
        {"untrained:vdn:dist", Arm::VDN, 0, true, "untrained:vdn:0:dist"},
        {"untrained:independent:5:dist", Arm::Independent, 5, true,
         "untrained:independent:5:dist"},
    };
    for (const Case& c : cases) {
        auto pol = make_eval_policy(c.spec, k, H, 1);
        CHECK_EQ(pol->name(), std::string(c.name));
        Learner& got = learner_of(*pol);
        CHECK_EQ(got.config().obs_dist_plane, c.dist);
        CHECK(got.arm() == c.arm);
        Learner want(make_cfg(c.arm, k, H, c.dist, c.seed));
        for (int n = 0; n < want.num_networks(); n++)
            CHECK(same_params(*want.online(n), *got.online(n)));
        CHECK_EQ(got.parameters_per_network(), c.dist ? kNetParametersDist : kNetParameters);
    }
    for (const char* bad : {"untrained:vdn:dist:3", "untrained:vdn:x", "untrained:dist",
                            "untrained:vdn:1:dist:dist"})
        CHECK(throws_as<std::exception>([&] { make_eval_policy(bad, k, H, 1); }));
}

PM_TEST(rl_distplane_six_plane_fixture_loads) {
    // A snapshot written by the pre-distance-plane code itself (commit ab580f3, see
    // tests/data/make_snap6_fixture.cpp), not by this code's save path: a change to the serialized
    // 6-plane format (meta keys, submodule or parameter names, a new parameter or buffer) would
    // break every E1/E3 snapshot and is caught here even if save and load change together.
    const int k = 2, H = 100;
    const std::string path = test::data_path("tests/data/snap6_ab580f3_vdn_k2.pt");
    const SnapshotMeta meta = read_snapshot_meta(path);
    CHECK_EQ(meta.obs_spec, std::string(kObsSpecVersion));
    CHECK_EQ(meta.net_shape, std::string(kNetShape));
    CHECK_EQ(meta.arm, std::string("vdn"));
    CHECK_EQ(meta.k, int64_t{2});
    CHECK_EQ(meta.num_networks, int64_t{1});
    CHECK_EQ(meta.commit, std::string("ab580f3"));
    CHECK_EQ(meta.updates, int64_t{20});
    CHECK(!snapshot_obs_dist_plane(meta));

    // The pm_eval path.
    auto pol = make_eval_policy("snapshot:" + path, k, H, 1);
    Learner& back = learner_of(*pol);
    CHECK(!back.config().obs_dist_plane);
    CHECK(back.arm() == Arm::VDN);
    CHECK_EQ(back.parameters_per_network(), kNetParameters);

    const Maze maps[2] = {Maze::load(test::data_path("maps/loops_a.txt")),
                          Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"))};
    std::ifstream in(test::data_path("tests/data/snap6_ab580f3_vdn_k2.q.txt"));
    CHECK(in.good());
    // A fresh learner with the fixture's seed: the loaded Q-values must differ from it (the
    // snapshot was trained for 20 updates), so a load that silently kept the initialisation fails.
    LearnerConfig fc;
    fc.arm = Arm::VDN;
    fc.k = k;
    fc.H = H;
    fc.seed = 11;
    fc.threads = 1;
    Learner fresh(fc);
    std::string line;
    int rows = 0, differs_from_fresh = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        int mi = -1, i = -1, slot = -1;
        std::string hex[4];
        ls >> mi >> i >> slot >> hex[0] >> hex[1] >> hex[2] >> hex[3];
        CHECK(!ls.fail());
        CHECK(mi >= 0 && mi < 2 && slot >= 0 && slot < k);
        if (ls.fail() || mi < 0 || mi >= 2 || slot < 0 || slot >= k) continue;
        Stream st(stream_key("snap6-fixture", static_cast<uint64_t>(mi), static_cast<uint64_t>(i)));
        const State s = sample_start(maps[mi], k, st);
        const auto q = back.q_values(maps[mi], s);
        const auto q0 = fresh.q_values(maps[mi], s);
        for (int a = 0; a < 4; a++) {
            const float want = std::strtof(hex[a].c_str(), nullptr);
            CHECK_EQ(q[slot][a], want); // exact: same weights, same encoding, same arithmetic
            if (q0[slot][a] != want) differs_from_fresh++;
        }
        rows++;
    }
    CHECK_EQ(rows, 2 * 6 * k);
    CHECK(differs_from_fresh > 0);

    // A 7-plane learner refuses it.
    LearnerConfig c7 = fc;
    c7.obs_dist_plane = true;
    Learner l7(c7);
    CHECK(throws_as<std::runtime_error>([&] { l7.load_snapshot(path); }));
}

// ---------------------------------------------------------------------------------------------
// (5) Configuration and a short run

PM_TEST(rl_distplane_config_parsing) {
    const TrainConfig def;
    CHECK(!def.obs_dist_plane);
    const TrainConfig e3 =
        train_config_from(load_key_values(test::data_path("configs/e3_template.cfg")));
    CHECK(!e3.obs_dist_plane);
    const std::string t0 = train_config_text(e3);
    CHECK(t0.find("\nobs_dist_plane=0\n") != std::string::npos);
    for (const char* on : {"obs_dist_plane=1\n", "obs_dist_plane=true\n", "obs_dist_plane=yes\n"})
        CHECK(train_config_from(parse_key_values(on)).obs_dist_plane);
    for (const char* off : {"obs_dist_plane=0\n", "obs_dist_plane=false\n", "obs_dist_plane=no\n"})
        CHECK(!train_config_from(parse_key_values(off)).obs_dist_plane);
    for (const char* bad : {"obs_dist_plane=2\n", "obs_dist_plane=\n", "obs_dist_plane=on\n",
                            "obs_dist_plane=-1\n", "obs_dist_plane=dist\n"})
        CHECK(throws_as<std::invalid_argument>([&] { train_config_from(parse_key_values(bad)); }));
    const TrainConfig on = train_config_from(parse_key_values("obs_dist_plane=1\n"));
    const std::string t1 = train_config_text(on);
    CHECK(t1.find("\nobs_dist_plane=1\n") != std::string::npos);
    CHECK_EQ(train_config_text(train_config_from(parse_key_values(t1))), t1);

    // Imitation: the key is accepted (0/1) and recorded only when on.
    const ImitateConfig i0 = imitate_config_from(KeyValues{});
    CHECK(!i0.obs_dist_plane);
    CHECK(imitate_config_text(i0).find("obs_dist_plane") == std::string::npos);
    const ImitateConfig i1 = imitate_config_from(parse_key_values("obs_dist_plane=1\n"));
    CHECK(i1.obs_dist_plane);
    CHECK(imitate_config_text(i1).find("\nobs_dist_plane=1\n") != std::string::npos);
    CHECK(throws_as<std::invalid_argument>(
        [&] { imitate_config_from(parse_key_values("obs_dist_plane=2\n")); }));
}

PM_TEST(rl_distplane_train_short_multimap_run) {
    // Two training maps (bordered + borderless), P3 opponents, the 7-plane observation.
    const std::string dir = dp_tmp_dir("train");
    write_text(dir + "/maps.txt", "maps/e3/train/rooms_b_s1001.txt\n"
                                  "maps/e3/train/maze_nb_s1001.txt\n");
    KeyValues kv = load_key_values(test::data_path("configs/smoke.cfg"));
    apply_overrides(kv, {"out_dir=" + dir + "/run", "maps_file=" + dir + "/maps.txt",
                         "opponent=P3", "opponent_mix=P3:1", "steps=1500", "warmup=500",
                         "val_every=1500", "val_limit=20", "exclude_starts=", "obs_dist_plane=1",
                         "arm=vdn"});
    const TrainConfig cfg = train_config_from(kv);
    const Maze ma = Maze::load(test::data_path("maps/e3/train/rooms_b_s1001.txt"));
    const Maze mb = Maze::load(test::data_path("maps/e3/train/maze_nb_s1001.txt"));
    const std::vector<const Maze*> expect = {&ma, &mb};
    int64_t batches = 0, bad_planes = 0, bad_rows = 0;
    TrainHooks hooks;
    hooks.on_batch = [&](const Replay& rp, const std::vector<int64_t>& idx, const JointBatch& jb,
                         const std::vector<const Maze*>&) {
        batches++;
        if (jb.obs.planes.size(1) != 7 || jb.next_obs.planes.size(1) != 7) bad_planes++;
        for (size_t b = 0; b < idx.size(); b += 7) {
            const ReplayEntry& e = rp.at(idx[b]);
            if (!rows_match7(jb.obs, static_cast<int64_t>(b) * 2, *expect[e.map],
                             rp.state(idx[b]), cfg.H))
                bad_rows++;
        }
    };
    const TrainResult r = train(cfg, kRoot, false, false, &hooks);
    CHECK_EQ(r.status, std::string("OK"));
    CHECK(batches > 0);
    CHECK_EQ(bad_planes, int64_t{0});
    CHECK_EQ(bad_rows, int64_t{0});
    const std::string run = read_file(dir + "/run/run.txt");
    CHECK(run.find("parameters_per_network=88357") != std::string::npos);
    CHECK(run.find("\nobs_dist_plane=1\n") != std::string::npos);
    CHECK(run.find(std::string("observation=") + kObsSpecVersionDist) != std::string::npos);
    const std::string snap = dir + "/run/snap_1500.pt";
    REQUIRE(fs::exists(snap));
    const SnapshotMeta meta = read_snapshot_meta(snap);
    CHECK_EQ(meta.obs_spec, std::string(kObsSpecVersionDist));
    CHECK(meta.extra.find("obs_dist_plane=1\n") != std::string::npos);
    auto pol = make_eval_policy("snapshot:" + snap, 2, cfg.H, 1);
    CHECK(learner_of(*pol).config().obs_dist_plane);
}

PM_TEST(rl_distplane_imitation_run) {
    // pm_imitate's run_imitation end to end with and without the plane, on a tiny maze (20x29
    // grid, a small loop of free cells) with exact P1 labels for H = 10: the learner, both
    // encode_batch calls (training and held-out) and the snapshot must follow obs_dist_plane, and
    // pm_eval's loader must rebuild the matching network from imitation.pt.
    const std::string dir = dp_tmp_dir("imitate");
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
    const std::string map_path = dir + "/tiny_imitate.txt";
    write_text(map_path, text);
    const Maze m = Maze::load(map_path);

    const int H = 10;
    StartSet val;
    val.map_name = m.name();
    val.map_sha256 = m.file_sha256();
    val.k = 2;
    val.purpose = "test";
    for (int i = 0; i < 6; i++) {
        Stream st(stream_key("distplane-imitate-val", 0, static_cast<uint64_t>(i)));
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
        c.out_dir = dir + (dist ? "/out7" : "/out6");
        c.obs_dist_plane = dist;
        const ImitateResult res = run_imitation(c, d.out_path, kRoot, false);
        CHECK_EQ(static_cast<int>(res.epochs.size()), 1 + c.epochs); // epoch 0: before training
        CHECK(res.train_states > 0 && res.heldout_states > 0);
        for (const ImitateEpoch& e : res.epochs)
            CHECK(std::isfinite(e.train_loss) && std::isfinite(e.heldout_loss));

        const std::string snap = c.out_dir + "/imitation.pt";
        const SnapshotMeta meta = read_snapshot_meta(snap);
        CHECK_EQ(meta.obs_spec, std::string(dist ? kObsSpecVersionDist : kObsSpecVersion));
        CHECK_EQ(meta.net_shape, std::string(dist ? kNetShapeDist : kNetShape));
        CHECK_EQ(meta.extra.find("obs_dist_plane=1\n") != std::string::npos, dist);
        CHECK_EQ(read_file(c.out_dir + "/imitate.txt").find("obs_dist_plane=1") !=
                     std::string::npos,
                 dist);
        auto pol = make_eval_policy("snapshot:" + snap, 2, H, 1);
        Learner& back = learner_of(*pol);
        CHECK_EQ(back.config().obs_dist_plane, dist);
        CHECK_EQ(back.parameters_per_network(), dist ? kNetParametersDist : kNetParameters);
    }
}
