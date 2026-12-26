#include "shaping.hpp"

#include <stdexcept>

namespace pm {

const char* shaping_potential_name(ShapingPotential p) {
    switch (p) {
    case ShapingPotential::Bfs:
        return "bfs";
    }
    return "?";
}

ShapingPotential parse_shaping_potential(std::string_view s) {
    if (s == "bfs") return ShapingPotential::Bfs;
    throw std::invalid_argument("unknown shaping_potential '" + std::string(s) +
                                "' (supported: bfs)");
}

double shaping_potential(const Maze& m, const State& s, double coef) {
    if (coef == 0.0) return 0.0;
    const int D = m.diameter();
    if (D <= 0 || s.k <= 0) return 0.0;
    long sum = 0;
    for (int i = 0; i < s.k; i++)
        sum += m.dist(s.ghost[static_cast<size_t>(i)], s.pac);
    return -coef * static_cast<double>(sum) /
           (static_cast<double>(s.k) * static_cast<double>(D));
}

bool line_of_sight(const Maze& m, int g, int p) {
    if (g == p) return true;
    const bool same_row = m.row(g) == m.row(p), same_col = m.col(g) == m.col(p);
    if (!same_row && !same_col) return false;
    // A step never changes the row (LEFT / RIGHT) or the column (UP / DOWN), also across a wrap
    // edge, so only the two directions along the shared line can reach p.
    for (int dir : {same_row ? LEFT : UP, same_row ? RIGHT : DOWN}) {
        for (int c = m.neighbor(g, dir); c >= 0 && c != g; c = m.neighbor(c, dir))
            if (c == p) return true;
    }
    return false;
}

int sight_count(const Maze& m, const State& s) {
    int n = 0;
    for (int i = 0; i < s.k; i++)
        n += line_of_sight(m, s.ghost[static_cast<size_t>(i)], s.pac) ? 1 : 0;
    return n;
}

double sight_fraction(const Maze& m, const State& s) {
    if (s.k <= 0) return 0.0;
    return static_cast<double>(sight_count(m, s)) / static_cast<double>(s.k);
}

double sight_potential(const Maze& m, const State& s, double coef) {
    if (coef == 0.0) return 0.0;
    return coef * sight_fraction(m, s);
}

} // namespace pm
