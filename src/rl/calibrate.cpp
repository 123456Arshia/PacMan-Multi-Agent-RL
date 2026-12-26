#include "calibrate.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace pm {

namespace {

std::string num(double v) {
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, r.ptr);
}

double r2(double sse, double sum, double sum2, int64_t n) {
    if (n <= 0) return 0.0;
    const double sst = sum2 - sum * sum / static_cast<double>(n);
    return sst > 0.0 ? 1.0 - sse / sst : 0.0;
}

} // namespace

std::string CalibReport::text() const {
    std::ostringstream o;
    o << "rows=" << rows << "\n"
      << "episodes=" << episodes << "\n"
      << "captured_episodes=" << captured_episodes << "\n"
      << "fit_rows=" << fit_rows << "\n"
      << "heldout_rows=" << heldout_rows << "\n"
      << "mean_G=" << num(mean_G) << "\n"
      << "beta_ls=" << num(beta_ls) << "\n"
      << "beta=" << num(beta) << "\n"
      << "clamped_lo=" << (clamped_lo ? 1 : 0) << "\n"
      << "clamped_hi=" << (clamped_hi ? 1 : 0) << "\n"
      << "floor_forced=" << (floor_forced ? 1 : 0) << "\n"
      << "beta_rule=" << (beta_rule_floor ? "floor" : "ls") << "\n"
      << "gap_median=" << num(gap_median) << "\n"
      << "bias=" << num(bias) << "\n"
      << "ridge=" << num(ridge) << "\n"
      << "r2_fit_ls=" << num(r2_fit_ls) << "\n"
      << "r2_heldout_ls=" << num(r2_heldout_ls) << "\n"
      << "r2_fit_used=" << num(r2_fit_used) << "\n"
      << "r2_heldout_used=" << num(r2_heldout_used) << "\n"
      << "qtot_min=" << num(qtot_min) << "\n"
      << "qtot_max=" << num(qtot_max) << "\n"
      << "qtot_mean=" << num(qtot_mean) << "\n"
      << "mean_delta=" << num(mean_delta) << "\n";
    return o.str();
}

ReplayReturns replay_returns(const Replay& replay, double gamma) {
    ReplayReturns r;
    const int64_t n = replay.size();
    // Oldest stored entry: 0 while the ring has not wrapped, else the write position.
    const int64_t first = n < replay.capacity() ? 0 : replay.next();
    r.index.resize(static_cast<size_t>(n));
    r.G.assign(static_cast<size_t>(n), 0.0);
    r.episode.assign(static_cast<size_t>(n), -1);
    for (int64_t j = 0; j < n; j++)
        r.index[static_cast<size_t>(j)] = (first + j) % replay.capacity();
    // Backwards: G_j = r_j + gamma * G_{j+1} inside an episode.
    double g = 0.0;
    bool inside = false; // inside a finished episode
    for (int64_t j = n - 1; j >= 0; j--) {
        const ReplayEntry& e = replay.at(r.index[static_cast<size_t>(j)]);
        if (e.done) {
            g = 0.0;
            inside = true;
        }
        if (!inside) continue;
        g = static_cast<double>(e.reward) + gamma * g;
        r.G[static_cast<size_t>(j)] = g;
        r.episode[static_cast<size_t>(j)] = 0; // numbered below
    }
    int64_t ep = 0;
    for (int64_t j = 0; j < n; j++) {
        if (r.episode[static_cast<size_t>(j)] < 0) continue;
        r.episode[static_cast<size_t>(j)] = ep;
        if (replay.at(r.index[static_cast<size_t>(j)]).done) ep++;
    }
    r.episodes = ep;
    return r;
}

std::vector<double> cholesky_solve(std::vector<double> a, std::vector<double> b, int n) {
    const auto at = [&](int i, int j) -> double& {
        return a[static_cast<size_t>(i) * static_cast<size_t>(n) + static_cast<size_t>(j)];
    };
    for (int j = 0; j < n; j++) {
        double d = at(j, j);
        for (int k = 0; k < j; k++)
            d -= at(j, k) * at(j, k);
        if (!(d > 0.0) || !std::isfinite(d))
            throw std::runtime_error("cholesky_solve: matrix is not positive definite");
        const double l = std::sqrt(d);
        at(j, j) = l;
        for (int i = j + 1; i < n; i++) {
            double s = at(i, j);
            for (int k = 0; k < j; k++)
                s -= at(i, k) * at(j, k);
            at(i, j) = s / l;
        }
    }
    for (int i = 0; i < n; i++) { // L y = b
        double s = b[static_cast<size_t>(i)];
        for (int k = 0; k < i; k++)
            s -= at(i, k) * b[static_cast<size_t>(k)];
        b[static_cast<size_t>(i)] = s / at(i, i);
    }
    for (int i = n - 1; i >= 0; i--) { // L^T x = y
        double s = b[static_cast<size_t>(i)];
        for (int k = i + 1; k < n; k++)
            s -= at(k, i) * b[static_cast<size_t>(k)];
        b[static_cast<size_t>(i)] = s / at(i, i);
    }
    return b;
}

CalibReport calibrate_value_head(Learner& learner, const std::vector<const Maze*>& mazes,
                                 const Replay& replay, int H, double gamma, double ridge_rel,
                                 bool beta_floor) {
    const LearnerConfig& lc = learner.config();
    if (learner.num_networks() != 1 || !lc.combine_max)
        throw std::runtime_error("calibrate: needs one shared network with combine=max");
    const int k = lc.k, F = lc.net_fc, P = F + 2; // unknowns: w (F), b, beta
    const ReplayReturns ret = replay_returns(replay, gamma);
    if (ret.episodes < 20)
        throw std::runtime_error("calibrate: only " + std::to_string(ret.episodes) +
                                 " finished episodes in the replay buffer (needs 20; raise warmup)");

    CalibReport rep;
    rep.episodes = ret.episodes;
    std::vector<int64_t> rows; // push-order positions of the used entries
    for (size_t j = 0; j < ret.index.size(); j++)
        if (ret.episode[j] >= 0) {
            rows.push_back(static_cast<int64_t>(j));
            if (replay.at(ret.index[j]).done && replay.at(ret.index[j]).type != 0)
                rep.captured_episodes++;
        }
    rep.rows = static_cast<int64_t>(rows.size());

    // Regressors of every used entry.
    std::vector<double> X(rows.size() * static_cast<size_t>(P));
    std::vector<double> gaps;
    {
        torch::NoGradGuard ng;
        NStep ns = learner.nstep_options();
        ns.n = 1;
        ns.shaping_coef = ns.sight_coef = ns.sight_bonus = 0.0;
        const int64_t chunk = 256;
        const float ninf = -std::numeric_limits<float>::infinity();
        for (size_t at = 0; at < rows.size(); at += static_cast<size_t>(chunk)) {
            const int64_t B =
                std::min<int64_t>(chunk, static_cast<int64_t>(rows.size() - at));
            std::vector<int64_t> idx(static_cast<size_t>(B));
            for (int64_t b = 0; b < B; b++)
                idx[static_cast<size_t>(b)] =
                    ret.index[static_cast<size_t>(rows[at + static_cast<size_t>(b)])];
            const JointBatch jb = build_batch(mazes, replay, idx, H, ns);
            const auto f = learner.online(0)->features(jb.obs.planes, jb.obs.ctx); // [B k, F]
            const auto a = learner.online(0)->advantage->forward(f);               // [B k, 4]
            const auto masked = a.masked_fill(jb.obs.legal.logical_not(), ninf);
            const auto top = std::get<0>(masked.topk(2, 1)); // [B k, 2], second = -inf if one legal
            const auto taken = a.gather(1, jb.actions.reshape({B * k, 1})).squeeze(1);
            const auto delta = (taken - top.select(1, 0)).to(torch::kFloat64).view({B, k}).sum(1);
            const auto fs = f.to(torch::kFloat64).view({B, k, F}).sum(1).contiguous(); // [B, F]
            const auto dc = delta.contiguous();
            const auto tc = top.contiguous();
            const double* fp = fs.data_ptr<double>();
            const double* dp = dc.data_ptr<double>();
            const float* tp = tc.data_ptr<float>();
            for (int64_t b = 0; b < B; b++) {
                double* x = &X[(at + static_cast<size_t>(b)) * static_cast<size_t>(P)];
                std::copy(fp + b * F, fp + (b + 1) * F, x);
                x[F] = static_cast<double>(k);
                x[F + 1] = dp[b];
                rep.mean_delta += dp[b];
            }
            for (int64_t r = 0; r < B * k; r++)
                if (std::isfinite(tp[r * 2 + 1]))
                    gaps.push_back(static_cast<double>(tp[r * 2]) -
                                   static_cast<double>(tp[r * 2 + 1]));
        }
    }
    rep.mean_delta /= static_cast<double>(rows.size());
    if (gaps.empty()) throw std::runtime_error("calibrate: no row with two legal actions");
    std::nth_element(gaps.begin(), gaps.begin() + static_cast<std::ptrdiff_t>(gaps.size() / 2),
                     gaps.end());
    rep.gap_median = gaps[gaps.size() / 2];
    if (!(rep.gap_median > 0.0))
        throw std::runtime_error("calibrate: the median advantage gap is 0");

    // Normal equations on the fit episodes.
    auto heldout = [&](size_t r) {
        return ret.episode[static_cast<size_t>(rows[r])] % 5 == 4;
    };
    auto target = [&](size_t r) { return ret.G[static_cast<size_t>(rows[r])]; };
    std::vector<double> A(static_cast<size_t>(P) * static_cast<size_t>(P), 0.0);
    std::vector<double> bvec(static_cast<size_t>(P), 0.0);
    for (size_t r = 0; r < rows.size(); r++) {
        rep.mean_G += target(r);
        if (heldout(r)) {
            rep.heldout_rows++;
            continue;
        }
        rep.fit_rows++;
        const double* x = &X[r * static_cast<size_t>(P)];
        const double g = target(r);
        for (int i = 0; i < P; i++) {
            if (x[i] == 0.0) continue;
            bvec[static_cast<size_t>(i)] += x[i] * g;
            double* arow = &A[static_cast<size_t>(i) * static_cast<size_t>(P)];
            for (int j = 0; j <= i; j++)
                arow[j] += x[i] * x[j];
        }
    }
    rep.mean_G /= static_cast<double>(rows.size());
    for (int i = 0; i < P; i++)
        for (int j = 0; j < i; j++)
            A[static_cast<size_t>(j) * static_cast<size_t>(P) + static_cast<size_t>(i)] =
                A[static_cast<size_t>(i) * static_cast<size_t>(P) + static_cast<size_t>(j)];
    double diag = 0.0;
    for (int i = 0; i < F; i++)
        diag += A[static_cast<size_t>(i) * static_cast<size_t>(P) + static_cast<size_t>(i)];
    rep.ridge = ridge_rel * diag / static_cast<double>(F);
    for (int i = 0; i < F; i++)
        A[static_cast<size_t>(i) * static_cast<size_t>(P) + static_cast<size_t>(i)] += rep.ridge;
    // A data set in which no ghost ever left the greedy action has a zero beta column; the tiny
    // term keeps the system solvable (beta_ls is then 0 and the clamp floor is used).
    A[static_cast<size_t>(P) * static_cast<size_t>(P) - 1] += 1e-12 + 1e-9 * rep.ridge;
    const std::vector<double> sol = cholesky_solve(A, bvec, P);
    rep.beta_ls = sol[static_cast<size_t>(F + 1)];
    rep.bias = sol[static_cast<size_t>(F)];

    const double lo = 0.005 / rep.gap_median, hi = 0.05 / rep.gap_median;
    double beta = rep.beta_ls;
    std::vector<double> used = sol; // w, b written to the network (and beta at F + 1)
    if (beta_floor) {
        // beta fixed by rule; w and b solve the ridge system of the first F + 1 unknowns with
        // the target G - beta * sum_i Delta_i: b_i - beta * A[i][F + 1].
        beta = lo;
        rep.beta_rule_floor = true;
        const int Q = F + 1;
        std::vector<double> Ar(static_cast<size_t>(Q) * static_cast<size_t>(Q));
        std::vector<double> br(static_cast<size_t>(Q));
        for (int i = 0; i < Q; i++) {
            for (int j = 0; j < Q; j++)
                Ar[static_cast<size_t>(i) * static_cast<size_t>(Q) + static_cast<size_t>(j)] =
                    A[static_cast<size_t>(i) * static_cast<size_t>(P) + static_cast<size_t>(j)];
            br[static_cast<size_t>(i)] =
                bvec[static_cast<size_t>(i)] -
                beta * A[static_cast<size_t>(i) * static_cast<size_t>(P) + static_cast<size_t>(F + 1)];
        }
        const std::vector<double> s2 = cholesky_solve(Ar, br, Q);
        for (int i = 0; i < Q; i++)
            used[static_cast<size_t>(i)] = s2[static_cast<size_t>(i)];
        used[static_cast<size_t>(F + 1)] = beta;
    } else if (!(beta >= lo)) {
        beta = lo;
        rep.clamped_lo = true;
    } else if (beta > hi) {
        beta = hi;
        rep.clamped_hi = true;
    }
    rep.bias = used[static_cast<size_t>(F)];
    std::vector<float> wf(static_cast<size_t>(F));
    for (int i = 0; i < F; i++)
        wf[static_cast<size_t>(i)] = static_cast<float>(used[static_cast<size_t>(i)]);
    const float bf = static_cast<float>(rep.bias);

    // Fit quality and the range of Q_tot with a given beta (the float32 head).
    auto measure = [&](double be, bool used) {
        double sse_f = 0, sse_h = 0, sum_f = 0, sum_h = 0, sq_f = 0, sq_h = 0;
        double qmin = std::numeric_limits<double>::infinity(), qmax = -qmin, qsum = 0;
        for (size_t r = 0; r < rows.size(); r++) {
            const double* x = &X[r * static_cast<size_t>(P)];
            double q = 0.0;
            if (used) {
                for (int i = 0; i < F; i++)
                    q += static_cast<double>(wf[static_cast<size_t>(i)]) * x[i];
                q += static_cast<double>(bf) * x[F] + be * x[F + 1];
            } else {
                for (int i = 0; i < P; i++)
                    q += sol[static_cast<size_t>(i)] * x[i];
            }
            const double g = target(r), e = g - q;
            if (heldout(r)) {
                sse_h += e * e;
                sum_h += g;
                sq_h += g * g;
            } else {
                sse_f += e * e;
                sum_f += g;
                sq_f += g * g;
            }
            qmin = std::min(qmin, q);
            qmax = std::max(qmax, q);
            qsum += q;
        }
        if (used) {
            rep.r2_fit_used = r2(sse_f, sum_f, sq_f, rep.fit_rows);
            rep.r2_heldout_used = r2(sse_h, sum_h, sq_h, rep.heldout_rows);
            rep.qtot_min = qmin;
            rep.qtot_max = qmax;
            rep.qtot_mean = qsum / static_cast<double>(rows.size());
        } else {
            rep.r2_fit_ls = r2(sse_f, sum_f, sq_f, rep.fit_rows);
            rep.r2_heldout_ls = r2(sse_h, sum_h, sq_h, rep.heldout_rows);
        }
    };
    measure(rep.beta_ls, false);
    measure(beta, true);
    if ((rep.qtot_min < -0.5 || rep.qtot_max > 1.5) && beta != lo) {
        beta = lo;
        rep.floor_forced = true;
        measure(beta, true);
    }
    rep.beta = beta;
    learner.set_value_head(wf, bf, beta);
    return rep;
}

} // namespace pm
