// Maze statistics against experiments/2026-11-08_feasibility/maps_tools/stats.json, legal masks.
#include "harness.hpp"

#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/sha256.hpp"

#include <string>
#include <vector>

using namespace pm;

namespace {

const std::vector<std::string> kMaps = {"arena_pillars", "branch_a", "choke_rooms",
                                        "loops_a",       "loops_b",  "vendored"};

// Minimal extraction from stats.json: the integers that follow "<key>": inside the object of map.
std::vector<long> json_ints(const std::string& json, const std::string& map, const std::string& key,
                            int count) {
    const size_t obj = json.find("\"" + map + "\": {");
    if (obj == std::string::npos) throw std::runtime_error("stats.json: no map " + map);
    const size_t k = json.find("\"" + key + "\":", obj);
    if (k == std::string::npos) throw std::runtime_error("stats.json: no key " + key);
    std::vector<long> out;
    size_t pos = k + key.size() + 3;
    while (static_cast<int>(out.size()) < count) {
        while (pos < json.size() && !(json[pos] == '-' || (json[pos] >= '0' && json[pos] <= '9')))
            pos++;
        size_t used = 0;
        out.push_back(std::stol(json.substr(pos, 32), &used));
        pos += used;
    }
    return out;
}

} // namespace

PM_TEST(maze_stats_match_stats_json) {
    const std::string json =
        read_file(test::data_path("experiments/2026-11-08_feasibility/maps_tools/stats.json"));
    for (const auto& name : kMaps) {
        const Maze m = Maze::load(test::data_path("maps/" + name + ".txt"));
        CHECK_EQ(m.name(), name);
        CHECK_EQ(m.rows(), 20);
        CHECK_EQ(m.cols(), 29);
        CHECK_EQ(json_ints(json, name, "components", 1)[0], 1L);
        CHECK_EQ(static_cast<long>(m.n()), json_ints(json, name, "free_cells", 1)[0]);
        CHECK_EQ(static_cast<long>(m.num_edges()), json_ints(json, name, "edges", 1)[0]);
        CHECK_EQ(static_cast<long>(m.diameter()), json_ints(json, name, "diameter", 1)[0]);
        CHECK_EQ(static_cast<long>(m.num_dead_ends()), json_ints(json, name, "1_dead_end", 1)[0]);
        CHECK_EQ(m.vendored(), name == "vendored");
        // Default starts.
        const auto p = json_ints(json, name, "pacman_start", 2);
        REQUIRE(m.pac_start() >= 0);
        CHECK_EQ(m.row(m.pac_start()), p[0]);
        CHECK_EQ(m.col(m.pac_start()), p[1]);
        const auto g = json_ints(json, name, "ghost_starts", 8);
        REQUIRE(m.ghost_starts().size() == 4u);
        for (int j = 0; j < 4; j++) {
            CHECK_EQ(m.row(m.ghost_starts()[j]), g[2 * j]);
            CHECK_EQ(m.col(m.ghost_starts()[j]), g[2 * j + 1]);
        }
        // Degree histogram.
        int hist[5] = {0, 0, 0, 0, 0};
        for (int c = 0; c < m.n(); c++)
            hist[m.degree(c)]++;
        CHECK_EQ(static_cast<long>(hist[2]), json_ints(json, name, "2_corridor_or_bend", 1)[0]);
        CHECK_EQ(static_cast<long>(hist[3]), json_ints(json, name, "3_T_junction", 1)[0]);
        CHECK_EQ(static_cast<long>(hist[4]), json_ints(json, name, "4_cross", 1)[0]);
        CHECK_EQ(m.file_sha256(), sha256_file(test::data_path("maps/" + name + ".txt")));
    }
}

PM_TEST(maze_cells_row_major_and_distances) {
    for (const auto& name : kMaps) {
        const Maze m = Maze::load(test::data_path("maps/" + name + ".txt"));
        int prev = -1;
        for (int c = 0; c < m.n(); c++) {
            const int key = m.row(c) * Maze::kCols + m.col(c);
            CHECK(key > prev);
            prev = key;
            CHECK_EQ(m.cell_of(m.row(c), m.col(c)), c);
            CHECK(!m.wall(m.row(c), m.col(c)));
        }
        for (int a = 0; a < m.n(); a += 7)
            for (int b = 0; b < m.n(); b++) {
                CHECK_EQ(m.dist(a, b), m.dist(b, a));
                CHECK(m.dist(a, b) >= m.manhattan(a, b));
                CHECK(m.dist(a, b) < 1000);
            }
        // Neighbour symmetry.
        for (int c = 0; c < m.n(); c++)
            for (int d = 0; d < 4; d++) {
                const int x = m.neighbor(c, d);
                if (x < 0) continue;
                const int back = d ^ 1; // UP<->DOWN, LEFT<->RIGHT
                CHECK_EQ(m.neighbor(x, back), c);
                CHECK_EQ(m.dist(c, x), 1);
            }
        CHECK(m.wall(-1, 0) && m.wall(0, 29) && m.wall(20, 3));
    }
}

PM_TEST(legal_mask_never_empty) {
    for (const auto& name : kMaps) {
        const Maze m = Maze::load(test::data_path("maps/" + name + ".txt"));
        int single = 0;
        for (int c = 0; c < m.n(); c++) {
            const uint8_t g = ghost_legal(m, c);
            const uint8_t p = pac_legal(m, c);
            CHECK(g != 0);
            CHECK(g < 16);
            CHECK_EQ(p, uint8_t(g | 16));
            CHECK_EQ(__builtin_popcount(g), m.degree(c));
            for (int d = 0; d < 4; d++)
                CHECK_EQ(bool(g >> d & 1), m.neighbor(c, d) >= 0);
            if (__builtin_popcount(g) == 1) single++;
        }
        if (name == "branch_a")
            CHECK_EQ(single, 23);
        else
            CHECK_EQ(single, 0);
    }
}

PM_TEST(vendored_gate_and_cage_are_walls) {
    const Maze m = Maze::load(test::data_path("maps/vendored.txt"));
    const std::string text = read_file(test::data_path("maps/vendored.txt"));
    std::vector<std::string> lines;
    size_t pos = 0;
    for (int r = 0; r < 20; r++) {
        const size_t e = text.find('\n', pos);
        lines.push_back(text.substr(pos, e - pos));
        pos = e + 1;
    }
    int checked = 0;
    for (int r = 0; r < 20; r++)
        for (int c = 0; c < 29; c++) {
            const char ch = lines[r][c];
            if (ch == '2' || ch == '3' || ch == 'g') {
                CHECK(m.wall(r, c));
                CHECK_EQ(m.cell_of(r, c), -1);
                checked++;
            }
            if (ch == '0' || ch == '4' || ch == 'p') CHECK(m.cell_of(r, c) >= 0);
        }
    CHECK(checked > 0);
}

PM_TEST(maze_rejects_malformed_input) {
    bool threw = false;
    try {
        Maze::from_text("111\n", "bad");
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    // A non-vendored map: '2', '3' and 'g' are free unless all three occur.
    std::string grid;
    for (int r = 0; r < 20; r++) {
        std::string line(29, '1');
        if (r > 0 && r < 19)
            for (int c = 1; c < 28; c++)
                line[c] = '0';
        if (r == 5) line[5] = 'p';
        if (r == 6) line[6] = '2';
        grid += line + "\n";
    }
    const Maze m = Maze::from_text(grid, "box");
    CHECK(!m.vendored());
    CHECK_EQ(m.n(), 18 * 27);
    CHECK(m.cell_of(6, 6) >= 0);
    CHECK(m.ghost_starts().empty());
}
