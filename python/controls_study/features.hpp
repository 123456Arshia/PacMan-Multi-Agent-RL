// The 43 joint-move features of pursuit/policy.py, compiled. test_controls.py requires
// bitwise equality with the Python definition on every layout family.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

// One joint move. dp, da, db, dx, dy are rows of the distance matrix.
inline void joint_features(const int16_t* d, const int16_t* links, const int64_t* deg,
                           const int16_t* junction, int n, int safe_before, int zero_before,
                           int p, int a, int b, int x, int y, float* out) {
    const int16_t *dp = d + (size_t)p*n, *rx = d + (size_t)x*n, *ry = d + (size_t)y*n;
    const int da = d[(size_t)p*n+a], db = d[(size_t)p*n+b], dx = dp[x], dy = dp[y];
    const int near = da < db ? da : db, far = da < db ? db : da;
    const int pn = dx < dy ? dx : dy, pf = dx < dy ? dy : dx;
    const int sep = d[(size_t)a*n+b], ps = rx[y];
    const double dmin = deg[x] < deg[y] ? deg[x] : deg[y], dmax = deg[x] < deg[y] ? deg[y] : deg[x];
    double f[43] = {near/10., far/20., pn/10., pf/20., double(pn-near), double(pf-far),
        double(near == 1), double(near == 2), double(pn == 0), double(pn == 1), double(pf <= 2),
        sep/20., ps/20., double(ps-sep), double(x == y), double(x == b && y == a),
        (da+db-sep)/20., (dx+dy-ps)/20., double(dx+dy == ps), deg[p]/4., dmin/4., dmax/4.};
    int16_t size = 0, atleast = 0, junctions = 0, reach = 0, close = 0, tied = 0, two = 0, slack = 0;
    for (int c = 0; c < n; c++) {
        const int16_t m = (int16_t)((rx[c] < ry[c] ? rx[c] : ry[c]) - dp[c]);
        const int16_t s = m > 0;
        size += s; atleast += m >= 0; junctions += (int16_t)(s & junction[c]);
        const int16_t r = s ? dp[c] : (int16_t)0;
        reach = r > reach ? r : reach;
        close += (int16_t)(s & (int16_t)(dp[c] <= 4)); tied += m == 0; two += m >= 2;
        slack += m > 0 ? m : (int16_t)0;
    }
    f[22] = double(size)/n; f[23] = std::log1p(double(size))/4;
    f[24] = std::asinh(double(size-safe_before))/3; f[25] = std::asinh(double(atleast-zero_before))/3;
    f[26] = std::log1p(double(junctions))/4; f[27] = reach/20.; f[28] = std::log1p(double(close))/3;
    f[29] = std::log1p(double(tied))/4; f[30] = std::log1p(double(two))/4; f[31] = std::log1p(double(slack))/6;
    int gap[5], option[5], count = 0, escape = -1, total = 0, zero = 0, one = 0, best = 0, up = 0;
    int far_sum = -1; int64_t degree = 0;
    for (int k = 0; k < 5; k++) {
        const int o = k < 4 ? links[(size_t)p*4+k] : p;
        if (o < 0) continue;
        const int u = rx[o], v = ry[o];
        int g = u < v ? u : v;
        if ((x == p && o == a) || (y == p && o == b)) g = 0;
        option[count] = o; gap[count++] = g; total += g;
        if (g > escape) escape = g;
        if (u+v > far_sum) far_sum = u+v;
    }
    for (int k = 0; k < count; k++) {
        zero += gap[k] == 0; one += gap[k] <= 1; best += gap[k] == escape; up += gap[k] > near;
        if (gap[k] == escape && deg[option[k]] > degree) degree = deg[option[k]];
    }
    f[32] = escape/10.; f[33] = escape-near; f[34] = double(total)/count-near;
    f[35] = double(zero)/count; f[36] = double(one)/count; f[37] = double(best)/count;
    f[38] = double(up)/count; f[39] = far_sum-da-db; f[40] = zero == count; f[41] = escape <= 1;
    f[42] = degree/4.;
    for (int k = 0; k < 43; k++) out[k] = (float)f[k];
}
