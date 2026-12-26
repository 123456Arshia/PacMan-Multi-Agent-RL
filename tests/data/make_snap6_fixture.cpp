// Generator of tests/data/snap6_ab580f3_vdn_k2.pt and snap6_ab580f3_vdn_k2.q.txt, the 6-plane
// snapshot fixture of rl_distplane_six_plane_fixture_loads (test_rl_distplane.cpp).
//
// It was compiled against, and linked with, the sources of commit ab580f3 (the last commit before
// the distance plane), so the fixture is a snapshot exactly as every E1/E3 run wrote it. It is not
// part of the build (the test CMake only globs test_<module>_*.cpp). To regenerate (only needed if
// the fixture is deliberately replaced; normally it must never change):
//   git archive ab580f3 | tar -x -C OLD && cmake -S OLD -B OLD/build ... && ninja -C OLD/build pm_rl
//   g++ -std=c++20 -O3 -I OLD/src make_snap6_fixture.cpp OLD/build/src/rl/libpm_rl.a \
//       OLD/build/src/exact/libpm_exact.a OLD/build/src/sim/libpm_sim.a <libtorch flags>
//   ./a.out REPO_ROOT OUT_DIR
//
// The snapshot holds a VDN learner (k = 2, H = 100, seed 11) after 20 updates on loops_a, so its
// weights differ from any fresh initialisation. The .q.txt file lists, per probe state, the online
// Q-values of both slots as exact hex floats. Probe states: sample_start(m, 2,
// Stream(stream_key("snap6-fixture", map, i))) for i = 0..5 on loops_a (map 0) and on the
// borderless E3 training map maze_nb_s1001 (map 1).
#include "rl/learner.hpp"
#include "rl/replay.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"

#include <cstdio>
#include <string>

using namespace pm;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s REPO_ROOT OUT_DIR\n", argv[0]);
        return 2;
    }
    const std::string root = argv[1], out = argv[2];
    const int k = 2, H = 100;
    const Maze maps[2] = {Maze::load(root + "/maps/loops_a.txt"),
                          Maze::load(root + "/maps/e3/train/maze_nb_s1001.txt")};

    LearnerConfig c;
    c.arm = Arm::VDN;
    c.k = k;
    c.H = H;
    c.gamma = 0.99;
    c.lr = 1e-3;
    c.nstep = 3;
    c.seed = 11;
    c.threads = 1;
    Learner l(c);

    Replay r(400, k);
    auto pac = make_scripted_pacman("P1");
    auto team = make_ghost_team("G2:0.3");
    for (uint64_t e = 0; r.size() < 400; e++) {
        Stream st(stream_key("snap6-fixture-fill", 0, e));
        State s = sample_start(maps[0], k, st);
        while (r.size() < 400) {
            const int pa = pac->act(maps[0], s, st);
            int ga[4] = {0, 0, 0, 0};
            team->act(maps[0], s, st, ga);
            const StepResult sr = step(maps[0], s, pa, ga, H);
            r.push(s, ga, sr.reward, sr.next, sr.done, sr.type, 0);
            if (sr.done) break;
            s = sr.next;
        }
    }
    Stream ss(stream_key("snap6-fixture-sample", 0, 0));
    for (int u = 0; u < 20; u++)
        l.update(maps[0], r, r.sample(32, ss));

    SnapshotMeta meta;
    meta.commit = "ab580f3";
    meta.joint_step = 400;
    meta.updates = l.updates();
    meta.epsilon = 0.5;
    meta.extra = "fixture=snap6_ab580f3_vdn_k2\nH=100\nmap=loops_a\n";
    l.save_snapshot(out + "/snap6_ab580f3_vdn_k2.pt", meta);

    FILE* f = std::fopen((out + "/snap6_ab580f3_vdn_k2.q.txt").c_str(), "w");
    std::fprintf(f, "# map i slot q0 q1 q2 q3 (exact hex floats; written by make_snap6_fixture.cpp "
                    "against ab580f3)\n");
    for (int mi = 0; mi < 2; mi++)
        for (uint64_t i = 0; i < 6; i++) {
            Stream st(stream_key("snap6-fixture", static_cast<uint64_t>(mi), i));
            const State s = sample_start(maps[mi], k, st);
            const auto q = l.q_values(maps[mi], s);
            for (int slot = 0; slot < k; slot++)
                std::fprintf(f, "%d %d %d %a %a %a %a\n", mi, static_cast<int>(i), slot,
                             static_cast<double>(q[slot][0]), static_cast<double>(q[slot][1]),
                             static_cast<double>(q[slot][2]), static_cast<double>(q[slot][3]));
        }
    std::fclose(f);
    return 0;
}
