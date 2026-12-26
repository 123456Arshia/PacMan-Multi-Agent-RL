// Many pursuits at once, for a GPU that scores all of their positions in one call.
//
// A World is one map with its P5 table and geometry, shared read-only. A Lane is one
// batch of episodes on one World against one evader, usually played by one model. The
// Fleet steps and encodes every lane with a few threads and packs the active rows of
// all lanes in lane order. Rules, evaders and the order of random draws are those of
// pursuit/_engine.pyx, which test_controls.py checks move by move.
#pragma once

#include "features.hpp"

#include "exact/forced_table.hpp"
#include "exact/opponents.hpp"
#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/rng.hpp"
#include "sim/startset.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fleet {

constexpr int kFeatures = 43;
constexpr int kJoint = 16;

struct World {
    pm::Maze maze;
    std::shared_ptr<const pm::ForcedTable> table;
    int n;
    std::vector<int16_t> dist, links, junction;
    std::vector<int64_t> degree;

    World(const std::string& map, const std::string& golden_dir)
        : maze(pm::Maze::load(map)),
          table(pm::load_or_build_forced_table(maze, pm::forced_table_golden_path(golden_dir, maze),
                                               false, 1)),
          n(maze.n()), dist(static_cast<size_t>(n) * n), links(static_cast<size_t>(n) * 4),
          junction(n), degree(n) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) dist[static_cast<size_t>(i) * n + j] = static_cast<int16_t>(maze.dist(i, j));
            for (int k = 0; k < 4; k++) {
                links[static_cast<size_t>(i) * 4 + k] = static_cast<int16_t>(maze.neighbor(i, k));
                degree[i] += maze.neighbor(i, k) >= 0;
            }
            junction[i] = degree[i] >= 3;
        }
    }

    // Fill 16 x 43 features of one position. Illegal pairs stay zero. Return the shaping
    // potential of pursuit/rl_train.py.
    float encode(const pm::State& s, float* out) const {
        const int p = s.pac, a = s.ghost[0], b = s.ghost[1];
        const int16_t *dp = &dist[static_cast<size_t>(p) * n], *da = &dist[static_cast<size_t>(a) * n],
                      *db = &dist[static_cast<size_t>(b) * n];
        int safe = 0, zero = 0;
        for (int c = 0; c < n; c++) {
            const int m = std::min(da[c], db[c]) - dp[c];
            safe += m > 0;
            zero += m >= 0;
        }
        std::fill(out, out + kJoint * kFeatures, 0.f);
        for (int j = 0; j < kJoint; j++) {
            const int x = links[static_cast<size_t>(a) * 4 + (j & 3)], y = links[static_cast<size_t>(b) * 4 + (j >> 2)];
            if (x < 0 || y < 0) continue;
            joint_features(dist.data(), links.data(), degree.data(), junction.data(), n, safe, zero,
                           p, a, b, x, y, out + j * kFeatures);
        }
        const double near = std::min(dp[a], dp[b]), far = std::max(dp[a], dp[b]);
        return static_cast<float>(0.25 * std::exp(-near / 8) + 0.15 * std::exp(-far / 16) +
                                  0.35 * std::exp(-safe / 35.));
    }
};

struct Lane {
    std::shared_ptr<const World> world;
    std::shared_ptr<pm::PacmanPolicy> evader;
    std::shared_ptr<pm::GhostTeamPolicy> script; // G4 when set, otherwise actions are supplied
    std::vector<pm::State> state;
    std::vector<pm::Stream> stream;
    std::vector<int> slot; // index within the start file
};

class Fleet {
public:
    Fleet(int lanes, int threads) : lanes_(lanes), offset_(lanes + 1, 0), threads_(std::max(1, threads)) {}

    // Load the first `count` starts of a frozen set into a lane.
    void assign(int lane, std::shared_ptr<const World> world, std::shared_ptr<pm::PacmanPolicy> evader,
                const pm::StartSet& starts, int count, bool scripted) {
        if (starts.k != 2 || count < 1 || count > static_cast<int>(starts.ids.size()))
            throw std::invalid_argument("Expected a two-pursuer start set of sufficient size");
        Lane& l = lanes_.at(lane);
        l = Lane{};
        l.world = std::move(world);
        l.evader = std::move(evader);
        if (scripted) l.script = pm::make_ghost_team("G4:0");
        for (int i = 0; i < count; i++) {
            l.state.push_back(starts.starts[i]);
            l.stream.emplace_back(pm::stream_key("eval-ties", 0, starts.ids[i]));
            l.slot.push_back(i);
        }
        index();
    }

    // Keep a prefix of each lane's active rows.
    void restrict(const int32_t* counts) {
        for (size_t i = 0; i < lanes_.size(); i++) {
            Lane& l = lanes_[i];
            if (counts[i] < 0 || counts[i] > static_cast<int>(l.slot.size()))
                throw std::invalid_argument("Invalid active prefix");
            l.state.resize(counts[i]);
            l.stream.resize(counts[i], pm::Stream(0));
            l.slot.resize(counts[i]);
        }
        index();
    }

    int lanes() const { return static_cast<int>(lanes_.size()); }
    int rows() const { return offset_.back(); }

    // Active count per lane, then slot and (evader, pursuer 0, pursuer 1) per row.
    void layout(int32_t* counts, int32_t* slots, int32_t* cells) const {
        for (size_t i = 0; i < lanes_.size(); i++) {
            const Lane& l = lanes_[i];
            counts[i] = static_cast<int32_t>(l.slot.size());
            for (size_t r = 0; r < l.slot.size(); r++) {
                const size_t k = offset_[i] + r;
                slots[k] = l.slot[r];
                cells[3 * k] = l.state[r].pac;
                cells[3 * k + 1] = l.state[r].ghost[0];
                cells[3 * k + 2] = l.state[r].ghost[1];
            }
        }
    }

    void encode(float* features, float* potential) const {
        each([&](int i) {
            const Lane& l = lanes_[i];
            for (size_t r = 0; r < l.slot.size(); r++) {
                const size_t k = offset_[i] + r;
                potential[k] = l.world->encode(l.state[r], features + k * kJoint * kFeatures);
            }
        });
    }

    // One simultaneous move everywhere. outcome per row: 0 continues, 1 capture, 2 timeout.
    // Finished rows leave their lane.
    void step(const int32_t* actions, uint8_t* outcome) {
        // Reject bad input before changing any episode.
        each([&](int i) {
            const Lane& l = lanes_[i];
            if (l.script) return;
            for (size_t r = 0; r < l.slot.size(); r++) {
                const int j = actions[offset_[i] + r];
                if (j < 0 || j >= kJoint || l.world->maze.neighbor(l.state[r].ghost[0], j & 3) < 0 ||
                    l.world->maze.neighbor(l.state[r].ghost[1], j >> 2) < 0)
                    throw std::invalid_argument("Illegal joint action");
            }
        });
        each([&](int i) {
            Lane& l = lanes_[i];
            size_t kept = 0;
            for (size_t r = 0; r < l.slot.size(); r++) {
                pm::Stream& rng = l.stream[r];
                const pm::Maze& maze = l.world->maze;
                const int move = l.evader->act(maze, l.state[r], rng);
                int pair[pm::kMaxGhosts];
                if (l.script) {
                    l.script->act(maze, l.state[r], rng, pair);
                } else {
                    // The archived evaluator draws once per pursuer even without exploration.
                    rng.uniform01();
                    rng.uniform01();
                    pair[0] = actions[offset_[i] + r] & 3;
                    pair[1] = actions[offset_[i] + r] >> 2;
                }
                const pm::StepResult result = pm::step(maze, l.state[r], move, pair, 100);
                outcome[offset_[i] + r] = result.captured ? 1 : result.timeout ? 2 : 0;
                if (result.captured || result.timeout) continue;
                l.state[kept] = result.next;
                l.stream[kept] = rng;
                l.slot[kept++] = l.slot[r];
            }
            l.state.resize(kept);
            l.stream.resize(kept, pm::Stream(0));
            l.slot.resize(kept);
        });
        index();
    }

private:
    std::vector<Lane> lanes_;
    std::vector<int> offset_;
    int threads_;

    void index() {
        for (size_t i = 0; i < lanes_.size(); i++)
            offset_[i + 1] = offset_[i] + static_cast<int>(lanes_[i].slot.size());
    }

    // Run body(lane) for every lane. Rethrow the first exception.
    template <class Body> void each(Body body) const {
        const int count = static_cast<int>(lanes_.size());
        const int workers = rows() < 64 ? 1 : std::min(threads_, count);
        std::atomic<int> next{0};
        std::exception_ptr error;
        std::mutex guard;
        auto work = [&] {
            try {
                for (int i = next++; i < count; i = next++) body(i);
            } catch (...) {
                const std::lock_guard<std::mutex> lock(guard);
                if (!error) error = std::current_exception();
                next = count;
            }
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < workers; t++) pool.emplace_back(work);
        work();
        for (std::thread& t : pool) t.join();
        if (error) std::rethrow_exception(error);
    }
};

} // namespace fleet
