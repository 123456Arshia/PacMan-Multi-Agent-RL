// Internal helpers shared by the exact solvers: compact neighbour lists and OpenMP glue.
#pragma once

#include "sim/game.hpp"
#include "sim/maze.hpp"
#include "sim/pacman.hpp"

#include <array>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pm::detail {

struct Adjacency {
    int n = 0;
    // Ghost moves of each cell in the order UP, DOWN, LEFT, RIGHT (legal ones only).
    std::vector<std::array<int, 4>> gcell, gdir;
    std::vector<int> ng;
    // Pac-Man options in the order STAY, UP, DOWN, LEFT, RIGHT (legal ones only), as in the
    // research code's M.po.
    std::vector<std::array<int, 5>> pcell, pdir;
    std::vector<int> np;

    explicit Adjacency(const Maze& m) : n(m.n()) {
        gcell.resize(n);
        gdir.resize(n);
        ng.assign(n, 0);
        pcell.resize(n);
        pdir.resize(n);
        np.assign(n, 0);
        for (int c = 0; c < n; c++) {
            for (int d = 0; d < 4; d++) {
                const int x = m.neighbor(c, d);
                if (x < 0) continue;
                gcell[c][ng[c]] = x;
                gdir[c][ng[c]] = d;
                ng[c]++;
            }
            for (int d : kPacOptionOrder) {
                const int x = m.neighbor(c, d);
                if (x < 0) continue;
                pcell[c][np[c]] = x;
                pdir[c][np[c]] = d;
                np[c]++;
            }
        }
    }
};

inline int resolve_threads(int threads) {
#ifdef _OPENMP
    return threads > 0 ? threads : omp_get_max_threads();
#else
    (void)threads;
    return 1;
#endif
}

} // namespace pm::detail
