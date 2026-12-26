// Hand-made borderless maps shared by the wrap-around tests (tests/test_sim_wrap.cpp,
// tests/test_exact_wrap.cpp).
#pragma once

#include "sim/maze.hpp"

#include <string>
#include <vector>

namespace pm::test::wrap {

inline Maze maze_from_grid(const std::vector<std::string>& g, const std::string& name) {
    std::string text;
    for (const auto& row : g)
        text += row + "\n";
    return Maze::from_text(text, name);
}

// 23 cells around the corner (0, 0) of the torus: the perimeter of the 5 x 5 block with rows
// {18, 19, 0, 1, 2} and columns {27, 28, 0, 1, 2}, the row-0 and column-0 lines through its middle,
// and a two-cell dead end (2, 3), (2, 4). Wrap edges: rows 18, 0, 2 (horizontal) and columns 27,
// 0, 2 (vertical).
inline Maze tiny_wrap_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    auto open = [&](int r, int c) { g[(r + 20) % 20][(c + 29) % 29] = '0'; };
    for (int i = -2; i <= 2; i++) {
        open(-2, i);
        open(2, i);
        open(i, -2);
        open(i, 2);
        open(0, i);
        open(i, 0);
    }
    open(2, 3);
    g[2][4] = 'p';
    g[18][27] = 'G';
    g[18][2] = 'G';
    return maze_from_grid(g, "tiny_wrap");
}

// A larger borderless grid: rows r % 3 == 0 and columns c % 5 == 0 are free (281 cells). Rows
// 0, 3, ..., 18 wrap horizontally, columns 0, 5, ..., 25 wrap vertically.
inline Maze grid_wrap_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int r = 0; r < 20; r++)
        for (int c = 0; c < 29; c++)
            if (r % 3 == 0 || c % 5 == 0) g[r][c] = '0';
    g[9][10] = 'p';
    g[0][0] = 'G';
    g[0][5] = 'G';
    g[18][0] = 'G';
    g[18][5] = 'G';
    return maze_from_grid(g, "grid_wrap");
}

// Wraps horizontally only: rows 1 and 18 span the full width; columns 1 and 27 join them; the
// top and bottom rows are walls.
inline Maze hwrap_only_maze() {
    std::vector<std::string> g(Maze::kRows, std::string(Maze::kCols, '1'));
    for (int c = 0; c < 29; c++) {
        g[1][c] = '0';
        g[18][c] = '0';
    }
    for (int r = 1; r <= 18; r++) {
        g[r][1] = '0';
        g[r][27] = '0';
    }
    g[1][1] = 'p';
    return maze_from_grid(g, "hwrap_only");
}

} // namespace pm::test::wrap
