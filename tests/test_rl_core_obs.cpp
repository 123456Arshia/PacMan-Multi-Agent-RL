// Observation encoder layout, batch builders and the replay ring buffer.
#include "rl/obs.hpp"
#include "rl/replay.hpp"
#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/rng.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <vector>

// LibTorch (c10/util/logging_is_not_google_glog.h) defines a fatal CHECK macro; the harness
// macros must win, so the harness is included last.
#undef CHECK
#include "harness.hpp"

using namespace pm;

namespace {

Maze load_map(const char* name) {
    return Maze::load(test::data_path(std::string("maps/") + name + ".txt"));
}

int cell(const Maze& m, int r, int c) {
    const int x = m.cell_of(r, c);
    REQUIRE(x >= 0);
    return x;
}

float pix(const std::vector<float>& planes, int p, int r, int c) {
    return planes[static_cast<size_t>(p * kObsPlaneCells + r * kObsCols + c)];
}

// Number of ones in a plane, and checks every value is 0 or 1.
int ones(const std::vector<float>& planes, int p) {
    int n = 0;
    for (int i = 0; i < kObsPlaneCells; i++) {
        const float v = planes[static_cast<size_t>(p * kObsPlaneCells + i)];
        CHECK(v == 0.0f || v == 1.0f);
        if (v == 1.0f) n++;
    }
    return n;
}

State random_state(const Maze& m, int k, int H, Stream& rng) {
    State s;
    s.k = k;
    s.pac = static_cast<int>(rng.uniform(static_cast<uint64_t>(m.n())));
    for (int j = 0; j < k; j++)
        s.ghost[j] = static_cast<int>(rng.uniform(static_cast<uint64_t>(m.n())));
    s.t = static_cast<int>(rng.uniform(static_cast<uint64_t>(H)));
    return s;
}

} // namespace

PM_TEST(rl_obs_layout_k3_slot1) {
    const Maze m = load_map("loops_a");
    const int H = 100;
    State s;
    s.k = 3;
    s.t = 25;
    s.pac = cell(m, 1, 3);
    s.ghost[0] = cell(m, 1, 7);
    s.ghost[1] = cell(m, 18, 1);
    s.ghost[2] = cell(m, 1, 1);
    std::vector<float> planes(kObsPlaneSize, -7.0f), ctx(kObsCtx, -7.0f);
    encode(m, s, 1, H, planes.data(), ctx.data());

    // Plane 0: walls, exactly Maze::wall.
    for (int r = 0; r < kObsRows; r++)
        for (int c = 0; c < kObsCols; c++)
            CHECK_EQ(pix(planes, 0, r, c), m.wall(r, c) ? 1.0f : 0.0f);
    // Plane 1: Pac-Man; plane 2: own ghost (slot 1).
    CHECK_EQ(ones(planes, 1), 1);
    CHECK_EQ(pix(planes, 1, 1, 3), 1.0f);
    CHECK_EQ(ones(planes, 2), 1);
    CHECK_EQ(pix(planes, 2, 18, 1), 1.0f);
    // Planes 3-5: slots 0, 2, 3 (self skipped); slot 3 inactive -> zero.
    CHECK_EQ(ones(planes, 3), 1);
    CHECK_EQ(pix(planes, 3, 1, 7), 1.0f);
    CHECK_EQ(ones(planes, 4), 1);
    CHECK_EQ(pix(planes, 4, 1, 1), 1.0f);
    CHECK_EQ(ones(planes, 5), 0);
    // ctx: one-hot slot 1, k/4, (H - t)/H.
    CHECK_EQ(ctx[0], 0.0f);
    CHECK_EQ(ctx[1], 1.0f);
    CHECK_EQ(ctx[2], 0.0f);
    CHECK_EQ(ctx[3], 0.0f);
    CHECK_EQ(ctx[4], 0.75f);
    CHECK_EQ(ctx[5], 0.75f);
}

PM_TEST(rl_obs_layout_slot_order_and_coincident_ghosts) {
    const Maze m = load_map("loops_a");
    const int H = 100;
    State s;
    s.k = 4;
    s.t = 99;
    s.pac = cell(m, 1, 3);
    s.ghost[0] = cell(m, 1, 5);
    s.ghost[1] = cell(m, 1, 6);
    s.ghost[2] = cell(m, 1, 5); // coincides with slot 0
    s.ghost[3] = cell(m, 1, 7);
    std::vector<float> planes(kObsPlaneSize), ctx(kObsCtx);

    const int col_of_slot[4] = {5, 6, 5, 7};
    for (int slot = 0; slot < 4; slot++) {
        encode(m, s, slot, H, planes.data(), ctx.data());
        CHECK_EQ(pix(planes, 2, 1, col_of_slot[slot]), 1.0f);
        CHECK_EQ(ones(planes, 2), 1);
        int p = 3;
        for (int j = 0; j < 4; j++) {
            if (j == slot) continue;
            CHECK_EQ(ones(planes, p), 1);
            CHECK_EQ(pix(planes, p, 1, col_of_slot[j]), 1.0f);
            p++;
        }
        for (int j = 0; j < 4; j++)
            CHECK_EQ(ctx[static_cast<size_t>(j)], j == slot ? 1.0f : 0.0f);
        CHECK_EQ(ctx[4], 1.0f);
        CHECK_EQ(ctx[5], 0.01f);
    }

    // k = 1: all teammate planes zero; k/4 = 0.25; t = 0 gives 1.
    State one;
    one.k = 1;
    one.t = 0;
    one.pac = s.pac;
    one.ghost[0] = s.ghost[3];
    encode(m, one, 0, H, planes.data(), ctx.data());
    CHECK_EQ(ones(planes, 3), 0);
    CHECK_EQ(ones(planes, 4), 0);
    CHECK_EQ(ones(planes, 5), 0);
    CHECK_EQ(ctx[4], 0.25f);
    CHECK_EQ(ctx[5], 1.0f);
    // Pac-Man and a ghost on the same cell each get their own plane.
    one.ghost[0] = one.pac;
    encode(m, one, 0, H, planes.data(), ctx.data());
    CHECK_EQ(pix(planes, 1, 1, 3), 1.0f);
    CHECK_EQ(pix(planes, 2, 1, 3), 1.0f);

    // Invalid slot is rejected.
    bool threw = false;
    try {
        encode(m, one, 1, H, planes.data(), ctx.data());
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
}

PM_TEST(rl_obs_batch_matches_single) {
    const Maze m = load_map("vendored");
    const int H = 100, k = 3;
    Stream rng(stream_key("test-rl-obs", 1, 0));
    std::vector<State> states;
    for (int i = 0; i < 9; i++)
        states.push_back(random_state(m, k, H, rng));
    const ObsBatch b = encode_batch(m, states, H);
    REQUIRE(b.planes.sizes() == torch::IntArrayRef({9 * k, 6, 20, 29}));
    REQUIRE(b.ctx.sizes() == torch::IntArrayRef({9 * k, 6}));
    REQUIRE(b.legal.sizes() == torch::IntArrayRef({9 * k, 4}));
    REQUIRE(b.legal.scalar_type() == torch::kBool);
    std::vector<float> planes(kObsPlaneSize), ctx(kObsCtx);
    for (int i = 0; i < 9; i++) {
        for (int slot = 0; slot < k; slot++) {
            const int64_t row = i * k + slot;
            encode(m, states[static_cast<size_t>(i)], slot, H, planes.data(), ctx.data());
            const auto ref_p = torch::from_blob(planes.data(), {6, 20, 29}, torch::kFloat32);
            const auto ref_c = torch::from_blob(ctx.data(), {6}, torch::kFloat32);
            CHECK(torch::equal(b.planes[row], ref_p));
            CHECK(torch::equal(b.ctx[row], ref_c));
            const uint8_t mask = ghost_legal(m, states[static_cast<size_t>(i)].ghost[slot]);
            for (int a = 0; a < 4; a++)
                CHECK_EQ(b.legal[row][a].item<bool>(), static_cast<bool>((mask >> a) & 1));
        }
    }
    for (int slot = 0; slot < k; slot++) {
        const ObsBatch one = encode_batch_slot(m, states.data(), 9, slot, H);
        const ObsBatch sel = select_slot(b, k, slot);
        CHECK(torch::equal(one.planes, sel.planes));
        CHECK(torch::equal(one.ctx, sel.ctx));
        CHECK(torch::equal(one.legal, sel.legal));
    }
}

PM_TEST(rl_replay_ring_sample_and_batch) {
    const Maze m = load_map("loops_a");
    const int k = 2, H = 100;
    Replay r(5, k);
    CHECK_EQ(r.size(), 0);
    Stream rng(stream_key("test-rl-replay", 0, 0));
    struct Pushed {
        State s, s2;
        int a[2];
        double rew;
        bool done;
        CaptureType type;
    };
    std::vector<Pushed> all;
    for (int i = 0; i < 8; i++) {
        Pushed p;
        p.s = random_state(m, k, H, rng);
        for (int j = 0; j < k; j++) {
            const uint8_t mask = ghost_legal(m, p.s.ghost[j]);
            int a = 0;
            while (!((mask >> a) & 1))
                a++;
            p.a[j] = a;
        }
        const StepResult sr = step(m, p.s, STAY, p.a, H);
        p.s2 = sr.next;
        // Entries 1 and 6 are (fake) captures, entry 3 a timeout.
        p.type = (i == 1 || i == 6) ? CaptureType::Swap : CaptureType::None;
        p.rew = p.type != CaptureType::None ? 1.0 : 0.0;
        p.done = p.type != CaptureType::None || i == 3;
        r.push(p.s, p.a, p.rew, p.s2, p.done, p.type);
        all.push_back(p);
        CHECK_EQ(r.size(), std::min<int64_t>(i + 1, 5));
        CHECK_EQ(r.pushed(), i + 1);
    }
    // Ring: storage slots 0..2 hold pushes 5..7, slots 3..4 hold pushes 3..4.
    const int which[5] = {5, 6, 7, 3, 4};
    for (int i = 0; i < 5; i++) {
        const Pushed& p = all[static_cast<size_t>(which[i])];
        CHECK(r.state(i) == p.s);
        CHECK(r.next_state(i) == p.s2);
        CHECK_EQ(r.at(i).act[0], static_cast<uint8_t>(p.a[0]));
        CHECK_EQ(r.at(i).act[1], static_cast<uint8_t>(p.a[1]));
        CHECK_EQ(r.reward(i), p.rew);
        CHECK_EQ(r.done(i), p.done);
        CHECK(r.capture_type(i) == p.type);
    }
    // Capture 1 was overwritten, capture 6 is held.
    CHECK_EQ(r.captures(), 1);

    // Sampling: deterministic per stream, in range, exactly stream.uniform(size) in order.
    Stream s1(stream_key("replay-sample", 3, 17)), s2(stream_key("replay-sample", 3, 17)),
        s3(stream_key("replay-sample", 3, 17));
    const auto i1 = r.sample(64, s1);
    const auto i2 = r.sample(64, s2);
    CHECK(i1 == i2);
    for (size_t j = 0; j < i1.size(); j++) {
        CHECK(i1[j] >= 0 && i1[j] < 5);
        CHECK_EQ(i1[j], static_cast<int64_t>(s3.uniform(5)));
    }

    const JointBatch jb = build_batch(m, r, {1, 3, 0}, H);
    CHECK_EQ(jb.B, 3);
    CHECK_EQ(jb.k, 2);
    REQUIRE(jb.actions.sizes() == torch::IntArrayRef({3, 2}));
    CHECK_EQ(jb.reward[0].item<float>(), 1.0f);
    CHECK_EQ(jb.done[0].item<bool>(), true);
    CHECK_EQ(jb.done[1].item<bool>(), true);
    CHECK_EQ(jb.done[2].item<bool>(), false);
    CHECK_EQ(jb.actions[1][1].item<int64_t>(), static_cast<int64_t>(all[3].a[1]));
    const std::vector<State> s_ref = {r.state(1), r.state(3), r.state(0)};
    const std::vector<State> s2_ref = {r.next_state(1), r.next_state(3), r.next_state(0)};
    const ObsBatch o = encode_batch(m, s_ref, H), o2 = encode_batch(m, s2_ref, H);
    CHECK(torch::equal(jb.obs.planes, o.planes));
    CHECK(torch::equal(jb.obs.ctx, o.ctx));
    CHECK(torch::equal(jb.next_obs.planes, o2.planes));
    CHECK(torch::equal(jb.next_obs.legal, o2.legal));
    CHECK(sizeof(ReplayEntry) <= 36);
}
