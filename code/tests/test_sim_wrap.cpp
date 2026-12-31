// Wrap-around (borderless) maps: neighbours, legal masks, BFS distances, the wrap-aware Manhattan
// distance, capture across a wrap edge, trace replay, heuristics, and the six bordered maps being
// unchanged.
#include "harness.hpp"
#include "test_sim_wrap_maps.hpp"

#include "sim/game.hpp"
#include "sim/heuristics.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"
#include "sim/sha256.hpp"
#include "sim/startset.hpp"
#include "sim/trace.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

using namespace pm;
using namespace pm::test::wrap;

namespace {

const std::vector<std::string> kMaps = {"arena_pillars", "branch_a", "choke_rooms",
                                        "loops_a",       "loops_b",  "vendored"};

int at(const Maze& m, int r, int c) {
    const int x = m.cell_of(r, c);
    if (x < 0)
        throw std::runtime_error("test: (" + std::to_string(r) + "," + std::to_string(c) +
                                 ") is not a cell");
    return x;
}

// Independent all-pairs BFS over the character grid with modular moves (wrap whenever the target
// across the edge is free), indexed by the maze's cell ids.
std::vector<int> grid_bfs(const Maze& m, int src) {
    std::vector<int> d(m.n(), -1);
    std::deque<int> q{src};
    d[src] = 0;
    while (!q.empty()) {
        const int u = q.front();
        q.pop_front();
        for (int dir = 0; dir < 4; dir++) {
            const int r = (m.row(u) + kDirRow[dir] + 20) % 20;
            const int c = (m.col(u) + kDirCol[dir] + 29) % 29;
            if (m.wall(r, c)) continue;
            const int v = m.cell_of(r, c);
            if (v < 0 || d[v] >= 0) continue;
            d[v] = d[u] + 1;
            q.push_back(v);
        }
    }
    return d;
}

} // namespace

PM_TEST(wrap_tiny_neighbours_and_masks) {
    const Maze m = tiny_wrap_maze();
    CHECK_EQ(m.n(), 23);
    CHECK(m.wraps());
    CHECK(m.wraps_horizontal());
    CHECK(m.wraps_vertical());
    CHECK_EQ(m.num_wrap_edges(), 6);
    const int o = at(m, 0, 0);
    CHECK_EQ(m.neighbor(o, UP), at(m, 19, 0));
    CHECK_EQ(m.neighbor(o, DOWN), at(m, 1, 0));
    CHECK_EQ(m.neighbor(o, LEFT), at(m, 0, 28));
    CHECK_EQ(m.neighbor(o, RIGHT), at(m, 0, 1));
    CHECK_EQ(m.neighbor(o, STAY), o);
    CHECK_EQ(m.degree(o), 4);
    CHECK_EQ(ghost_legal(m, o), uint8_t(0xF));
    CHECK_EQ(pac_legal(m, o), uint8_t(0x1F));
    // The reverse directions.
    CHECK_EQ(m.neighbor(at(m, 0, 28), RIGHT), o);
    CHECK_EQ(m.neighbor(at(m, 19, 0), DOWN), o);
    CHECK_EQ(m.neighbor(at(m, 19, 27), DOWN), at(m, 0, 27));
    CHECK_EQ(m.neighbor(at(m, 0, 27), UP), at(m, 19, 27));
    CHECK_EQ(m.neighbor(at(m, 18, 28), RIGHT), at(m, 18, 0));
    CHECK_EQ(m.neighbor(at(m, 2, 0), LEFT), at(m, 2, 28));
    // (1, 0): LEFT leads to (1, 28), a wall, so no wrap edge there; (19, 27) RIGHT is a wall.
    const int x = at(m, 1, 0);
    CHECK_EQ(m.neighbor(x, LEFT), -1);
    CHECK_EQ(ghost_legal(m, x), uint8_t((1 << UP) | (1 << DOWN)));
    CHECK_EQ(pac_legal(m, x), uint8_t((1 << UP) | (1 << DOWN) | (1 << STAY)));
    CHECK_EQ(m.neighbor(at(m, 19, 27), RIGHT), -1);
    // Every edge is symmetric and every mask non-empty.
    const int opp[4] = {DOWN, UP, RIGHT, LEFT};
    for (int c = 0; c < m.n(); c++) {
        CHECK(ghost_legal(m, c) != 0);
        for (int d = 0; d < 4; d++) {
            const int y = m.neighbor(c, d);
            if (y >= 0) CHECK_EQ(m.neighbor(y, opp[d]), c);
        }
    }
    // The wrap rule applies regardless of the legend: a horizontal-only map does not wrap rows.
    const Maze h = hwrap_only_maze();
    CHECK(h.wraps());
    CHECK(h.wraps_horizontal());
    CHECK(!h.wraps_vertical());
}

PM_TEST(wrap_bfs_and_manhattan) {
    for (const Maze& m : {tiny_wrap_maze(), grid_wrap_maze(), hwrap_only_maze()}) {
        for (int a = 0; a < m.n(); a++) {
            const auto d = grid_bfs(m, a);
            for (int b = 0; b < m.n(); b++) {
                REQUIRE(d[b] >= 0); // one component
                CHECK_EQ(static_cast<int>(m.dist(a, b)), d[b]);
                // Wrap-aware Manhattan: per axis min over wrap offsets, only on wrapping axes.
                int dr = std::abs(m.row(a) - m.row(b)), dc = std::abs(m.col(a) - m.col(b));
                if (m.wraps_vertical()) dr = std::min(dr, 20 - dr);
                if (m.wraps_horizontal()) dc = std::min(dc, 29 - dc);
                CHECK_EQ(m.manhattan(a, b), dr + dc);
                CHECK(m.manhattan(a, b) <= m.dist(a, b));
                CHECK_EQ(m.manhattan(a, b), m.manhattan(b, a));
            }
        }
    }
    const Maze m = tiny_wrap_maze();
    CHECK_EQ(m.dist(at(m, 0, 28), at(m, 0, 0)), 1);
    CHECK_EQ(m.dist(at(m, 19, 0), at(m, 0, 0)), 1);
    // Opposite corners of the 5 x 5 block across both wraps (the plain grid distance is 41).
    CHECK_EQ(m.dist(at(m, 18, 27), at(m, 2, 2)), 8);
    CHECK_EQ(m.manhattan(at(m, 0, 28), at(m, 0, 1)), 2);
    CHECK_EQ(m.manhattan(at(m, 18, 0), at(m, 2, 0)), 4);
    CHECK_EQ(m.manhattan(at(m, 18, 27), at(m, 2, 2)), 8);
    const Maze h = hwrap_only_maze();
    // Rows do not wrap on h: the Manhattan row offset is the plain one.
    CHECK_EQ(h.manhattan(at(h, 1, 1), at(h, 18, 1)), 17);
    CHECK_EQ(h.manhattan(at(h, 1, 1), at(h, 1, 27)), 3);
}

PM_TEST(wrap_capture_across_edge) {
    const Maze m = tiny_wrap_maze();
    const int a = at(m, 0, 0), b = at(m, 0, 28), far = at(m, 2, 4);
    const int ga[4] = {RIGHT, LEFT, 0, 0}; // ghost 1 at the dead end (2, 4) can only go LEFT
    State s;
    s.k = 2;
    s.ghost[1] = far;
    {
        // Swap across the horizontal wrap edge.
        s.pac = a;
        s.ghost[0] = b;
        const StepResult r = step(m, s, LEFT, ga, 100);
        CHECK(r.captured);
        CHECK(r.type == CaptureType::Swap);
        CHECK_EQ(r.next.pac, b);
        CHECK_EQ(r.next.ghost[0], a);
        CHECK_EQ(r.reward, 1.0);
        CHECK(r.done);
    }
    {
        // Ghost steps across the edge onto a staying Pac-Man.
        s.pac = a;
        s.ghost[0] = b;
        const StepResult r = step(m, s, STAY, ga, 100);
        CHECK(r.captured);
        CHECK(r.type == CaptureType::SameCell);
    }
    {
        // Follow across the edge: no capture.
        s.pac = a;
        s.ghost[0] = b;
        const StepResult r = step(m, s, RIGHT, ga, 100);
        CHECK(!r.captured);
        CHECK_EQ(r.next.pac, at(m, 0, 1));
        CHECK_EQ(r.next.ghost[0], a);
    }
    {
        // Swap across the vertical wrap edge (ghost moves DOWN from row 19 to row 0).
        const int top = at(m, 0, 27), bottom = at(m, 19, 27);
        s.pac = top;
        s.ghost[0] = bottom;
        const int gv[4] = {DOWN, LEFT, 0, 0};
        const StepResult r = step(m, s, UP, gv, 100);
        CHECK(r.captured);
        CHECK(r.type == CaptureType::Swap);
    }
}

PM_TEST(wrap_trace_replay_bit_exact_and_heuristics) {
    const Maze m = grid_wrap_maze();
    REQUIRE(m.wraps());
    int captured = 0, timeouts = 0, wrap_moves = 0;
    for (const char* spec : {"G1:0.1", "G2", "G3", "G4", "G5:0.2", "G0"}) {
        auto team = make_ghost_team(spec);
        for (const char* pspec : {"P1", "P2", "P3"}) {
            auto pac = make_scripted_pacman(pspec);
            for (int id = 0; id < 6; id++) {
                Trace tr;
                tr.run_id = "wrap test";
                tr.policy = team->name();
                tr.checkpoint = "none";
                tr.map = m.name();
                tr.map_sha256 = m.file_sha256();
                tr.k = 2;
                tr.H = 100;
                tr.start_id = id;
                tr.rng_key = stream_key("eval-ties", 11, id);
                Stream starts(stream_key("train-starts", 11, id));
                Stream rng(tr.rng_key);
                State s = sample_start(m, 2, starts);
                tr.start = s;
                while (true) {
                    TraceStep st;
                    st.s = s;
                    st.a_pac = pac->act(m, s, rng);
                    team->act(m, s, rng, st.a_ghost.data());
                    for (int j = 0; j < 2; j++)
                        st.mask_ghost[j] = ghost_legal(m, s.ghost[j]);
                    const StepResult r = step(m, s, st.a_pac, st.a_ghost.data(), tr.H);
                    st.reward = r.reward;
                    tr.steps.push_back(st);
                    auto jumped = [&](int from, int to) {
                        return std::abs(m.row(from) - m.row(to)) > 1 ||
                               std::abs(m.col(from) - m.col(to)) > 1;
                    };
                    wrap_moves += jumped(s.pac, r.next.pac);
                    for (int j = 0; j < 2; j++)
                        wrap_moves += jumped(s.ghost[j], r.next.ghost[j]);
                    s = r.next;
                    if (r.done) {
                        tr.end = r.captured ? EndReason::Captured : EndReason::Timeout;
                        tr.end_step = r.next.t;
                        tr.end_type = r.type;
                        break;
                    }
                }
                const std::string text = trace_to_text(m, tr);
                const Trace back = trace_from_text(text, m);
                CHECK_EQ(trace_to_text(m, back), text);
                const ReplayResult rr = replay_trace(m, back);
                if (!rr.ok) std::fprintf(stderr, "  replay error: %s\n", rr.error.c_str());
                CHECK(rr.ok);
                captured += tr.end == EndReason::Captured;
                timeouts += tr.end == EndReason::Timeout;
            }
        }
    }
    CHECK(captured > 0);
    CHECK(wrap_moves > 0);
    std::fprintf(stderr, "  wrapped traces: %d captured, %d timeouts, %d moves across an edge\n",
                 captured, timeouts, wrap_moves);
}

PM_TEST(wrap_heuristics_use_wrapped_geometry) {
    const Maze m = tiny_wrap_maze();
    State s;
    s.k = 1;
    // Ghost at (0, 1), Pac-Man at (0, 27): LEFT to (0, 0) is Manhattan 2 across the wrap (27
    // without it), RIGHT to (0, 2) is 4 (25 without it). G1 (Manhattan) and G2 (BFS) must both
    // step LEFT; without the wrap G1 would step RIGHT.
    s.pac = at(m, 0, 27);
    s.ghost[0] = at(m, 0, 1);
    for (GhostRule rule : {GhostRule::G1, GhostRule::G2}) {
        const auto dist = team_distribution(rule, m, s);
        REQUIRE(dist.size() == 1u);
        CHECK_EQ(joint_action(dist[0].joint, 0), static_cast<int>(LEFT));
    }
    // P2 (Manhattan flee) from (0, 0) with a ghost at (0, 2): moving LEFT to (0, 28) is
    // Manhattan 3 from the ghost; UP (19, 0) and DOWN (1, 0) are 3 as well; RIGHT is 1, STAY 2.
    s.pac = at(m, 0, 0);
    s.ghost[0] = at(m, 0, 2);
    const uint8_t sup = pacman_support(PacRule::P2, m, s);
    CHECK_EQ(sup, uint8_t((1 << LEFT) | (1 << UP) | (1 << DOWN)));
}

PM_TEST(wrap_bordered_maps_unchanged) {
    // Solid outer walls: no wrap edges, Manhattan is the plain one, and no move leaves the grid.
    for (const auto& name : kMaps) {
        const Maze m = Maze::load(test::data_path("maps/" + name + ".txt"));
        CHECK(!m.wraps());
        CHECK_EQ(m.num_wrap_edges(), 0);
        for (int a = 0; a < m.n(); a++) {
            for (int d = 0; d < 4; d++) {
                const int y = m.neighbor(a, d);
                if (y < 0) continue;
                CHECK_EQ(m.row(y), m.row(a) + kDirRow[d]);
                CHECK_EQ(m.col(y), m.col(a) + kDirCol[d]);
            }
            for (int b = a; b < m.n(); b += 7)
                CHECK_EQ(m.manhattan(a, b),
                         std::abs(m.row(a) - m.row(b)) + std::abs(m.col(a) - m.col(b)));
        }
    }
}

namespace {

// Wrap edges per axis: horizontal edges join (r, 0) and (r, 28), vertical edges (0, c) and (19, c).
std::pair<int, int> wrap_edges_hv(const Maze& m) {
    int h = 0, v = 0;
    for (int a = 0; a < m.n(); a++) {
        if (m.col(a) == Maze::kCols - 1 && m.neighbor(a, RIGHT) >= 0) h++;
        if (m.row(a) == Maze::kRows - 1 && m.neighbor(a, DOWN) >= 0) v++;
    }
    return {h, v};
}

// Independent bipartiteness check: two-colour by BFS parity from cell 0 over the character grid
// (grid_bfs) and look for an edge, wrap edges included, joining two cells of the same colour.
bool bipartite_by_grid_bfs(const Maze& m) {
    const std::vector<int> d = grid_bfs(m, 0);
    for (int u = 0; u < m.n(); u++)
        for (int dir = 0; dir < 4; dir++) {
            const int r = (m.row(u) + kDirRow[dir] + 20) % 20;
            const int c = (m.col(u) + kDirCol[dir] + 29) % 29;
            if (m.wall(r, c)) continue;
            const int v = m.cell_of(r, c);
            if (v >= 0 && d[u] % 2 == d[v] % 2) return false;
        }
    return true;
}

int free_cells(const Maze& m) {
    int f = 0;
    for (int r = 0; r < Maze::kRows; r++)
        for (int c = 0; c < Maze::kCols; c++)
            f += !m.wall(r, c);
    return f;
}

// The map's file hash equals map_sha256 in its P5 golden file configs/p5_<name>.txt.
void check_golden_hash(const Maze& m) {
    const std::string golden = test::data_path("configs/p5_" + m.name() + ".txt");
    REQUIRE(std::filesystem::exists(golden));
    const std::string text = read_file(golden);
    const size_t at = text.find("\nmap_sha256=");
    REQUIRE(at != std::string::npos);
    CHECK_EQ(text.substr(at + 12, 64), m.file_sha256());
}

// A map written by scripts/gen_maps.py: one component that holds every free cell, 110 <= n <=
// 260, no isolated cell, default starts (ghosts at maze distance >= 8 from Pac-Man), borderless
// ("_nb_" in the file name) exactly when it wraps, and the generator's own statistics (comment line
// "# n N walls W wrap_edges E (h H v V) dead_ends D ...") agree with the simulator's view of the
// map. `min_wrap_per_axis`: minimum horizontal and vertical wrap edges of a borderless map.
void check_generated_map(const std::filesystem::path& path, int min_wrap_per_axis, int salt) {
    const Maze m = Maze::load(path.string());
    CHECK_EQ(m.n(), free_cells(m));
    CHECK(m.n() >= 110 && m.n() <= 260);
    for (int c = 0; c < m.n(); c++)
        CHECK(m.degree(c) >= 1);
    REQUIRE(m.pac_start() >= 0);
    CHECK_EQ(m.ghost_starts().size(), 4u);
    for (int g : m.ghost_starts())
        CHECK(m.dist(m.pac_start(), g) >= 8);
    const bool borderless = path.filename().string().find("_nb_") != std::string::npos;
    CHECK_EQ(m.wraps(), borderless);
    const auto [h, v] = wrap_edges_hv(m);
    CHECK_EQ(h + v, m.num_wrap_edges());
    if (borderless) {
        CHECK(m.num_wrap_edges() >= 4);
        CHECK(h >= min_wrap_per_axis);
        CHECK(v >= min_wrap_per_axis);
    }
    // Bipartite: checked against an independent two-colouring (grid BFS with modular moves).
    CHECK_EQ(m.bipartite(), bipartite_by_grid_bfs(m));
    if (!m.wraps_horizontal()) CHECK(m.bipartite());
    const std::string text = read_file(path.string());
    const size_t at_n = text.find("\n# n ");
    REQUIRE(at_n != std::string::npos);
    std::istringstream line(text.substr(at_n + 1, text.find('\n', at_n + 1) - at_n - 1));
    std::string hash, key_n, key_walls, walls, key_wrap, key_h, key_v, key_dead;
    int n = -1, wrap = -1, wh = -1, wv = -1, dead = -1;
    line >> hash >> key_n >> n >> key_walls >> walls >> key_wrap >> wrap >> key_h >> wh >> key_v >>
        wv;
    char paren = 0;
    line >> paren >> key_dead >> dead;
    CHECK_EQ(paren, ')');
    CHECK_EQ(key_dead, std::string("dead_ends"));
    CHECK_EQ(n, m.n());
    CHECK_EQ(wrap, m.num_wrap_edges());
    CHECK_EQ(wh, h);
    CHECK_EQ(wv, v);
    CHECK_EQ(dead, m.num_dead_ends());
    // Protocol R must be able to sample a start.
    Stream rng(stream_key("wrap-gen-test", 1, salt));
    const State s = sample_start(m, 2, rng);
    CHECK(valid_start(m, s));
}

std::vector<std::filesystem::path> txt_files(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> files;
    for (const auto& e : std::filesystem::directory_iterator(dir))
        if (e.path().extension() == ".txt") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    return files;
}

} // namespace

PM_TEST(wrap_generated_maps_valid) {
    // The batch written by scripts/gen_maps.py --batch (maps/gen, seeds 1-20), if present.
    const std::filesystem::path dir = test::data_path("maps/gen");
    if (!std::filesystem::exists(dir)) {
        std::fprintf(stderr, "  maps/gen not present; skipped\n");
        return;
    }
    int count = 0, wrapped = 0;
    for (const auto& path : txt_files(dir)) {
        check_generated_map(path, 1, count++);
        wrapped += path.filename().string().find("_nb_") != std::string::npos;
    }
    std::fprintf(stderr, "  %d generated maps checked (%d wrap)\n", count, wrapped);
}

PM_TEST(wrap_e3_maps_valid) {
    // The E3 maps (maps/e3/README.md): 24 train, 6 validation and 6 test maps from
    // scripts/gen_maps.py, each with the generator constraints, at least 2 horizontal and 2
    // vertical wrap edges when borderless, a P5 golden file for this exact file, and the trainer's
    // lists (train_maps.txt, val_set.txt, test_set.txt) naming exactly these maps.
    const std::pair<const char*, size_t> splits[] = {{"train", 24}, {"val", 6}, {"test", 6}};
    int count = 0;
    std::vector<std::string> listed_train, listed_val, listed_test;
    for (const auto& [split, expected] : splits) {
        const auto files = txt_files(test::data_path(std::string("maps/e3/") + split));
        CHECK_EQ(files.size(), expected);
        int borderless = 0;
        for (const auto& path : files) {
            check_generated_map(path, 2, 1000 + count++);
            check_golden_hash(Maze::load(path.string()));
            borderless += path.filename().string().find("_nb_") != std::string::npos;
        }
        CHECK_EQ(static_cast<size_t>(2 * borderless), expected); // half of each split
    }
    // The list files: train_maps.txt has one map path per line; val_set.txt and test_set.txt have
    // "<map> <starts> P5" lines whose start sets load on their map (hash, name, k = 2, valid).
    auto lines_of = [](const std::string& rel) {
        std::vector<std::string> out;
        std::istringstream in(read_file(test::data_path(rel)));
        std::string l;
        while (std::getline(in, l))
            if (!l.empty() && l[0] != '#') out.push_back(l);
        return out;
    };
    const auto train = lines_of("maps/e3/train_maps.txt");
    CHECK_EQ(train.size(), 24u);
    for (const auto& l : train)
        CHECK(l.rfind("maps/e3/train/", 0) == 0 && std::filesystem::exists(test::data_path(l)));
    const std::pair<const char*, size_t> sets[] = {{"maps/e3/val_set.txt", 6},
                                                   {"maps/e3/test_set.txt", 18}};
    for (const auto& [rel, expected] : sets) {
        const auto lines = lines_of(rel);
        CHECK_EQ(lines.size(), expected);
        for (const auto& l : lines) {
            std::istringstream in(l);
            std::string map_path, starts_path, opp;
            in >> map_path >> starts_path >> opp;
            CHECK_EQ(opp, std::string("P5"));
            CHECK(map_path.rfind("maps/e3/train/", 0) != 0); // never a training map
            const Maze m = Maze::load(test::data_path(map_path));
            check_golden_hash(m);
            const StartSet ss = StartSet::load(test::data_path(starts_path), m);
            CHECK_EQ(ss.k, 2);
            CHECK_EQ(ss.starts.size(),
                     std::string(rel).find("val") != std::string::npos ? size_t{200} : size_t{500});
            for (const State& s : ss.starts)
                CHECK(valid_start(m, s));
        }
    }
    std::fprintf(stderr, "  %d E3 maps checked\n", count);
}

PM_TEST(wrap_test_borderless_maps_valid) {
    // maps/test_borderless/<name>_wrap.txt (scripts/e3_maps.py wrap_version): the handcrafted map
    // with 2 tunnel rows and 2 tunnel columns opened in the outer wall. 20 x 29, one component
    // holding every free cell, exactly 2 horizontal and 2 vertical wrap edges, n = bordered n + 8,
    // only the 8 tunnel cells differ from the bordered map, and a P5 golden file for this file.
    for (const auto& name : kMaps) {
        const Maze b = Maze::load(test::data_path("maps/" + name + ".txt"));
        const Maze m = Maze::load(test::data_path("maps/test_borderless/" + name + "_wrap.txt"));
        CHECK_EQ(m.n(), free_cells(m));
        CHECK_EQ(m.n(), b.n() + 8);
        const auto [h, v] = wrap_edges_hv(m);
        CHECK_EQ(h, 2);
        CHECK_EQ(v, 2);
        CHECK_EQ(m.num_wrap_edges(), 4);
        CHECK(!m.bipartite());
        int changed = 0;
        for (int r = 0; r < Maze::kRows; r++)
            for (int c = 0; c < Maze::kCols; c++)
                if (m.wall(r, c) != b.wall(r, c)) {
                    changed++;
                    CHECK(b.wall(r, c)); // only walls are opened
                    CHECK(r == 0 || r == Maze::kRows - 1 || c == 0 || c == Maze::kCols - 1);
                }
        CHECK_EQ(changed, 8);
        check_golden_hash(m);
    }
}

PM_TEST(wrap_bipartite_and_parity) {
    // Regression (review e3fix): the evaluator's start parity was the wrap-aware Manhattan parity,
    // which differs from the BFS parity on borderless maps, and borderless maps with a horizontal
    // wrap edge are not bipartite at all.
    for (const auto& name : kMaps) {
        const Maze m = Maze::load(test::data_path("maps/" + name + ".txt"));
        CHECK(m.bipartite());
        for (int a = 0; a < m.n(); a++)
            for (int b = 0; b < m.n(); b++)
                CHECK_EQ(m.dist(a, b) % 2, m.manhattan(a, b) % 2);
    }
    const Maze w = Maze::load(test::data_path("maps/test_borderless/loops_a_wrap.txt"));
    CHECK(!w.bipartite());
    // The reviewer's case: BFS distance 16, wrap-aware Manhattan 15.
    CHECK_EQ(w.dist(at(w, 0, 12), at(w, 1, 27)), 16);
    CHECK_EQ(w.manhattan(at(w, 0, 12), at(w, 1, 27)), 15);
    // Vertical wraps only (20 rows: (0, c) and (19, c) have different colours): still bipartite.
    {
        std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
        for (int r = 0; r < Maze::kRows; r++)
            g[r][5] = g[r][9] = '0';
        for (int c = 5; c <= 9; c++)
            g[10][c] = '0';
        g[10][7] = 'p';
        const Maze v = maze_from_grid(g, "vwrap");
        CHECK(v.wraps_vertical());
        CHECK(!v.wraps_horizontal());
        CHECK(v.bipartite());
        for (int a = 0; a < v.n(); a++)
            for (int b = 0; b < v.n(); b++)
                CHECK_EQ(v.dist(a, b) % 2, (v.row(a) + v.col(a) + v.row(b) + v.col(b)) % 2);
    }
    // Horizontal wraps only (29 columns: (r, 0) and (r, 28) have the same colour): not bipartite.
    {
        std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
        for (int c = 0; c < Maze::kCols; c++)
            g[4][c] = '0';
        g[4][3] = 'p';
        const Maze hm = maze_from_grid(g, "hwrap");
        CHECK(hm.wraps_horizontal());
        CHECK(!hm.bipartite());
        CHECK_EQ(hm.n(), 29); // a single odd cycle of length 29
    }
}
