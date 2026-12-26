#include "maze.hpp"

#include "sha256.hpp"

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <stdexcept>

namespace pm {

namespace {

std::string stem_of(const std::string& path) {
    size_t slash = path.find_last_of('/');
    std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
    size_t dot = base.find_last_of('.');
    return dot == std::string::npos ? base : base.substr(0, dot);
}

// The grid index reached from grid index x in direction d (0..3), wrapping around the grid edges.
// Whether the move is allowed (the target is free) is checked by the caller: since the source is
// free, a free target across the edge is exactly a wrap edge.
inline int step_index(int x, int d) {
    const int r = (x / Maze::kCols + kDirRow[d] + Maze::kRows) % Maze::kRows;
    const int c = (x % Maze::kCols + kDirCol[d] + Maze::kCols) % Maze::kCols;
    return r * Maze::kCols + c;
}

} // namespace

Maze Maze::load(const std::string& path) {
    return from_text(read_file(path), stem_of(path));
}

Maze Maze::from_text(const std::string& text, const std::string& name) {
    Maze m;
    m.name_ = name;
    m.sha256_ = sha256_hex(text);

    std::vector<std::string> grid;
    size_t pos = 0;
    while (static_cast<int>(grid.size()) < kRows && pos <= text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos) {
            if (pos == text.size()) break;
            end = text.size();
        }
        std::string line = text.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        grid.push_back(line);
        pos = end + 1;
    }
    if (static_cast<int>(grid.size()) != kRows)
        throw std::runtime_error("maze " + name + ": fewer than 20 lines");
    for (int r = 0; r < kRows; r++)
        if (static_cast<int>(grid[r].size()) != kCols)
            throw std::runtime_error("maze " + name + ": line " + std::to_string(r) +
                                     " is not 29 characters");

    bool has2 = false, has3 = false, hasg = false;
    for (const auto& line : grid)
        for (char ch : line) {
            has2 |= ch == '2';
            has3 |= ch == '3';
            hasg |= ch == 'g';
        }
    m.vendored_ = has2 && has3 && hasg;

    int pr = -1, pc = -1;
    std::vector<std::pair<int, int>> ghosts;
    for (int r = 0; r < kRows; r++)
        for (int c = 0; c < kCols; c++) {
            const char ch = grid[r][c];
            bool w = ch == '1';
            if (m.vendored_ && (ch == '2' || ch == '3' || ch == 'g')) w = true;
            m.wall_[r * kCols + c] = w;
            if (ch == 'p' && pr < 0) {
                pr = r;
                pc = c;
            }
            if (ch == 'G' && static_cast<int>(ghosts.size()) < kMaxGhosts) ghosts.push_back({r, c});
        }
    if (m.vendored_ && ghosts.empty()) ghosts = {{7, 12}, {7, 13}, {7, 15}, {7, 16}};

    // Connected components of free cells (4-neighbourhood, with wrap edges).
    std::array<int, kRows * kCols> comp;
    comp.fill(-1);
    std::vector<int> comp_size;
    for (int s = 0; s < kRows * kCols; s++) {
        if (m.wall_[s] || comp[s] >= 0) continue;
        const int id = static_cast<int>(comp_size.size());
        int size = 0;
        std::deque<int> q{s};
        comp[s] = id;
        while (!q.empty()) {
            const int x = q.front();
            q.pop_front();
            size++;
            for (int d = 0; d < 4; d++) {
                const int y = step_index(x, d);
                if (m.wall_[y] || comp[y] >= 0) continue;
                comp[y] = id;
                q.push_back(y);
            }
        }
        comp_size.push_back(size);
    }
    if (comp_size.empty()) throw std::runtime_error("maze " + name + ": no free cells");
    int chosen = -1;
    if (pr >= 0) {
        chosen = comp[pr * kCols + pc];
    } else {
        chosen = static_cast<int>(std::max_element(comp_size.begin(), comp_size.end()) -
                                  comp_size.begin());
    }

    // Cell ids: row-major order of the chosen component.
    m.id_.fill(-1);
    for (int s = 0; s < kRows * kCols; s++)
        if (comp[s] == chosen) {
            m.id_[s] = m.n_++;
            m.row_.push_back(s / kCols);
            m.col_.push_back(s % kCols);
        }
    if (m.n_ > 65535) throw std::runtime_error("maze too large");

    m.nb_.assign(m.n_, {-1, -1, -1, -1});
    m.deg_.assign(m.n_, 0);
    for (int i = 0; i < m.n_; i++)
        for (int d = 0; d < 4; d++) {
            const int j = m.id_[step_index(m.row_[i] * kCols + m.col_[i], d)];
            m.nb_[i][d] = j;
            if (j < 0) continue;
            m.deg_[i]++;
            const int r = m.row_[i] + kDirRow[d], c = m.col_[i] + kDirCol[d];
            const bool across = r < 0 || r >= kRows || c < 0 || c >= kCols;
            if (across && (d == DOWN || d == RIGHT)) m.num_wrap_edges_++; // count each edge once
            if (across && (d == LEFT || d == RIGHT)) m.wrap_h_ = true;
            if (across && (d == UP || d == DOWN)) m.wrap_v_ = true;
        }

    m.dist_.assign(static_cast<size_t>(m.n_) * m.n_, UINT16_MAX);
    std::vector<int> q;
    q.reserve(m.n_);
    for (int s = 0; s < m.n_; s++) {
        uint16_t* D = &m.dist_[static_cast<size_t>(s) * m.n_];
        q.clear();
        q.push_back(s);
        D[s] = 0;
        for (size_t h = 0; h < q.size(); h++) {
            const int u = q[h];
            for (int d = 0; d < 4; d++) {
                const int v = m.nb_[u][d];
                if (v >= 0 && D[v] == UINT16_MAX) {
                    D[v] = D[u] + 1;
                    q.push_back(v);
                }
            }
        }
    }

    // Diameter: the component is connected, so every entry is finite.
    for (uint16_t d : m.dist_)
        m.diameter_ = std::max<int>(m.diameter_, d);

    // Two-colourable iff no edge joins two cells at the same distance parity from cell 0 (the
    // component is connected, so BFS layers from one root give a proper colouring if one exists).
    for (int i = 0; i < m.n_ && m.bipartite_; i++)
        for (int d = 0; d < 4; d++) {
            const int j = m.nb_[i][d];
            if (j >= 0 && m.dist_[i] % 2 == m.dist_[j] % 2) {
                m.bipartite_ = false;
                break;
            }
        }

    if (pr >= 0) m.pac_start_ = m.cell_of(pr, pc);
    for (auto [r, c] : ghosts) {
        const int j = m.cell_of(r, c);
        if (j < 0)
            throw std::runtime_error("maze " + name + ": default ghost start off the component");
        m.ghost_starts_.push_back(j);
    }
    return m;
}

int Maze::manhattan(int a, int b) const {
    int dr = std::abs(row_[a] - row_[b]), dc = std::abs(col_[a] - col_[b]);
    if (wrap_v_) dr = std::min(dr, kRows - dr);
    if (wrap_h_) dc = std::min(dc, kCols - dc);
    return dr + dc;
}

bool Maze::wall(int r, int c) const {
    if (r < 0 || r >= kRows || c < 0 || c >= kCols) return true;
    return wall_[r * kCols + c];
}

int Maze::num_edges() const {
    int s = 0;
    for (int d : deg_)
        s += d;
    return s / 2;
}

int Maze::num_dead_ends() const {
    int s = 0;
    for (int d : deg_)
        s += d == 1;
    return s;
}

} // namespace pm
