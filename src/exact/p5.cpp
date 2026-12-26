#include "p5.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <stdexcept>

namespace pm {

namespace {

void check_state(const Maze& m, const ForcedTable& w, const State& s) {
    if (s.k != 2) throw std::invalid_argument("P5: k must be 2");
    if (w.n() != m.n() || w.map_sha256() != m.file_sha256())
        throw std::invalid_argument("P5: table built for another map");
}

} // namespace

int p5_option_time(const Maze& m, const ForcedTable& w, int p, int g0, int g1, int o) {
    int T = kP5Inf;
    for (int d0 = 0; d0 < 4; d0++) {
        const int an = m.neighbor(g0, d0);
        if (an < 0) continue;
        const bool c0 = captures(p, o, g0, an);
        for (int d1 = 0; d1 < 4; d1++) {
            const int bn = m.neighbor(g1, d1);
            if (bn < 0) continue;
            int v;
            if (c0 || captures(p, o, g1, bn)) {
                v = 1;
            } else {
                const uint16_t x = w.at(o, an, bn);
                v = x == ForcedTable::kNotForced ? kP5Inf : 1 + static_cast<int>(x);
            }
            if (v < T) T = v;
            if (T == 1) return 1;
        }
    }
    return T;
}

long long p5_option_key(const Maze& m, const ForcedTable& w, int p, int g0, int g1, int o) {
    const int T = p5_option_time(m, w, p, g0, g1, o);
    long long sec = 0;
    if (T == kP5Inf) sec = std::min(m.dist(o, g0), m.dist(o, g1));
    return static_cast<long long>(T) * 1024 + sec;
}

uint8_t p5_support(const Maze& m, const ForcedTable& w, const State& s) {
    check_state(m, w, s);
    const uint8_t legal = pac_legal(m, s.pac);
    long long best = LLONG_MIN;
    uint8_t mask = 0;
    for (int dir : kPacOptionOrder) {
        if (!(legal >> dir & 1)) continue;
        const long long kx =
            p5_option_key(m, w, s.pac, s.ghost[0], s.ghost[1], m.neighbor(s.pac, dir));
        if (kx > best) {
            best = kx;
            mask = static_cast<uint8_t>(1u << dir);
        } else if (kx == best) {
            mask |= static_cast<uint8_t>(1u << dir);
        }
    }
    return mask;
}

P5Policy::P5Policy(std::shared_ptr<const ForcedTable> table, double eta)
    : table_(std::move(table)), eta_(eta) {
    if (!table_) throw std::invalid_argument("P5Policy: null table");
    if (!(eta >= 0.0 && eta <= 1.0)) throw std::invalid_argument("P5Policy: eta not in [0,1]");
}

int P5Policy::act(const Maze& m, const State& s, Stream& rng) {
    check_state(m, *table_, s);
    const uint8_t legal = pac_legal(m, s.pac);
    if (eta_ > 0.0 && rng.uniform01() < eta_) {
        int opts[5], no = 0;
        for (int dir : kPacOptionOrder)
            if (legal >> dir & 1) opts[no++] = dir;
        return opts[rng.uniform(no)];
    }
    long long best = LLONG_MIN;
    int cnt = 0, choice = STAY;
    for (int dir : kPacOptionOrder) {
        if (!(legal >> dir & 1)) continue;
        const long long kx =
            p5_option_key(m, *table_, s.pac, s.ghost[0], s.ghost[1], m.neighbor(s.pac, dir));
        if (kx > best) {
            best = kx;
            cnt = 1;
            choice = dir;
        } else if (kx == best) {
            cnt++;
            if (rng.uniform(cnt) == 0) choice = dir;
        }
    }
    return choice;
}

std::string P5Policy::name() const {
    if (eta_ == 0.0) return "P5";
    char buf[64];
    std::snprintf(buf, sizeof buf, "P5eta:%g", eta_);
    return buf;
}

} // namespace pm
