// Maze: the 20x29 grid, its free component, neighbours and all-pairs BFS distances.
//
// Wrap-around (borderless maps): moving off an edge of the grid re-enters on the opposite edge
// when both edge cells are free. A horizontal wrap edge joins (r, 0) and (r, 28) when both are
// free; a vertical wrap edge joins (0, c) and (19, c) when both are free. The rule applies to every
// map; a map with a solid outer wall has no wrap edges and behaves exactly as before. Wrap edges
// are ordinary edges of the maze graph (neighbor, degree, components, dist), so everything built
// on them (step, capture, legal masks, the exact solvers, P5, the heuristics) handles them.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace pm {

enum Dir : int { UP = 0, DOWN = 1, LEFT = 2, RIGHT = 3, STAY = 4 };

inline constexpr int kDirRow[5] = {-1, 1, 0, 0, 0};
inline constexpr int kDirCol[5] = {0, 0, -1, 1, 0};
inline constexpr int kMaxGhosts = 4;

class Maze {
public:
    static constexpr int kRows = 20;
    static constexpr int kCols = 29;

    // Reads the first 20 lines (each exactly 29 characters, a trailing '\r' is ignored).
    // Throws std::runtime_error on malformed input.
    static Maze load(const std::string& path);
    // Builds from the file's full contents; `name` is used as name().
    static Maze from_text(const std::string& text, const std::string& name);

    int rows() const { return kRows; }
    int cols() const { return kCols; }
    int n() const { return n_; }

    // -1 if (r, c) is outside the grid or not in the component.
    int cell_of(int r, int c) const {
        if (r < 0 || r >= kRows || c < 0 || c >= kCols) return -1;
        return id_[r * kCols + c];
    }
    std::pair<int, int> rc_of(int cell) const { return {row_[cell], col_[cell]}; }
    int row(int cell) const { return row_[cell]; }
    int col(int cell) const { return col_[cell]; }

    // dir 0..3: the neighbouring cell (across a wrap edge if the move leaves the grid) or -1 if
    // blocked; dir STAY: the cell itself.
    int neighbor(int cell, int dir) const { return dir == STAY ? cell : nb_[cell][dir]; }
    // Number of open directions (0..4) of a cell.
    int degree(int cell) const { return deg_[cell]; }

    uint16_t dist(int a, int b) const { return dist_[static_cast<size_t>(a) * n_ + b]; }
    const uint16_t* dist_row(int a) const { return &dist_[static_cast<size_t>(a) * n_]; }
    // Wrap-aware Manhattan distance: per axis the shorter of the direct and the wrapped offset,
    // where the wrapped offset (rows: 20 - |dr|, columns: 29 - |dc|) is used only if the
    // component has at least one wrap edge along that axis. Equal to |dr| + |dc| on bordered maps.
    int manhattan(int a, int b) const;

    // True if the component has at least one wrap edge.
    bool wraps() const { return wrap_h_ || wrap_v_; }
    // Wrap edges joining column 0 and column 28 (horizontal) / row 0 and row 19 (vertical).
    bool wraps_horizontal() const { return wrap_h_; }
    bool wraps_vertical() const { return wrap_v_; }
    int num_wrap_edges() const { return num_wrap_edges_; }
    // True if the component's graph is bipartite (two-colourable), so that every path between two
    // cells has the parity of their distance: dist(a, b) % 2 is then the invariant colour
    // difference. Every bordered grid map is bipartite (colour (r + c) % 2). A closed walk that
    // winds w_h times around the horizontal axis and w_v times around the vertical one has length
    // = 29 w_h + 20 w_v (mod 2) = w_h (mod 2), so a map is non-bipartite exactly when some cycle
    // winds an odd number of times through the horizontal wrap edges (those join (r, 0) and
    // (r, 28), cells of equal (r + c) colour). Vertical wraps alone never break bipartiteness, and
    // horizontal wraps break it only if the free region spans the full width (e.g. the
    // maps/test_borderless tunnels; most F_open / F_rooms borderless maps stay bipartite).
    bool bipartite() const { return bipartite_; }

    // True for wall characters and for coordinates outside the grid. A free cell outside the
    // component is not a wall (but has cell_of == -1).
    bool wall(int r, int c) const;

    const std::string& file_sha256() const { return sha256_; }
    const std::string& name() const { return name_; }
    bool vendored() const { return vendored_; }

    // Default starts: -1 / empty if the map has none.
    int pac_start() const { return pac_start_; }
    const std::vector<int>& ghost_starts() const { return ghost_starts_; }

    // Largest BFS distance between two cells of the component (computed once at load; O(1)).
    int diameter() const { return diameter_; }
    int num_edges() const;
    int num_dead_ends() const;

private:
    std::string name_, sha256_;
    bool vendored_ = false;
    std::array<bool, kRows * kCols> wall_{};
    std::array<int, kRows * kCols> id_{};
    int n_ = 0;
    std::vector<int> row_, col_, deg_;
    std::vector<std::array<int, 4>> nb_;
    std::vector<uint16_t> dist_;
    int diameter_ = 0;
    int pac_start_ = -1;
    std::vector<int> ghost_starts_;
    bool wrap_h_ = false, wrap_v_ = false;
    int num_wrap_edges_ = 0;
    bool bipartite_ = true;
};

} // namespace pm
