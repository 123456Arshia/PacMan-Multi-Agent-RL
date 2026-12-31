#include "imitate.hpp"

#include "exact/exact.hpp"
#include "exact/opponents.hpp"
#include "learner.hpp"
#include "obs.hpp"
#include "provenance.hpp"
#include "sim/sha256.hpp"
#include "sim/startset.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace pm {

namespace fs = std::filesystem;

namespace {

int64_t cfg_int(const std::string& key, const std::string& v) {
    size_t pos = 0;
    long long x = 0;
    try {
        x = std::stoll(v, &pos);
    } catch (...) {
        pos = std::string::npos;
    }
    if (pos != v.size()) throw std::invalid_argument("config: bad integer for " + key);
    return x;
}

double cfg_double(const std::string& key, const std::string& v) {
    size_t pos = 0;
    double x = 0;
    try {
        x = std::stod(v, &pos);
    } catch (...) {
        pos = std::string::npos;
    }
    if (pos != v.size() || !std::isfinite(x))
        throw std::invalid_argument("config: bad number for " + key);
    return x;
}

// Shortest representation that round-trips.
std::string fmt(double v) {
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, r.ptr);
}

std::string fmt6(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!tok.empty()) out.push_back(tok);
    return out;
}

using StartKey = std::array<int, 3>;

struct Sample {
    State s;
    uint16_t joint = 0;   // canonical joint action
    uint16_t mask = 0;    // optimal set
    int32_t heldout = -1; // index into the held-out extras, -1 for training samples
};

struct HeldoutExtra {
    std::array<float, 16> q; // Q_h(s, j); NaN for illegal j
    double v = 0.0;          // V_h(s)
};

// Q_h(s, j) for every joint j (NaN where illegal) from V_{h-1} (null: h = 1, V_0 = 0).
void joint_values(const Maze& m, const PacmanModel& pac, const State& s, double gamma,
                  const double* vprev, std::array<double, 16>& q) {
    const int n = m.n();
    const uint8_t sup = pac.support(s);
    const uint8_t legal = pac_legal(m, s.pac);
    const int nl = std::popcount(static_cast<unsigned>(legal));
    const double cm = (1.0 - pac.eta) / std::popcount(static_cast<unsigned>(sup));
    const double cl = pac.eta > 0.0 ? pac.eta / nl : 0.0;
    q.fill(std::numeric_limits<double>::quiet_NaN());
    const uint8_t la = ghost_legal(m, s.ghost[0]), lb = ghost_legal(m, s.ghost[1]);
    for (int a = 0; a < 4; a++) {
        if (!((la >> a) & 1)) continue;
        const int an = m.neighbor(s.ghost[0], a);
        for (int b = 0; b < 4; b++) {
            if (!((lb >> b) & 1)) continue;
            const int bn = m.neighbor(s.ghost[1], b);
            double v = 0.0;
            for (int d = 0; d < 5; d++) {
                if (!((legal >> d) & 1)) continue;
                const double w = (((sup >> d) & 1) ? cm : 0.0) + cl;
                if (w == 0.0) continue;
                const int o = m.neighbor(s.pac, d);
                if (captures(s.pac, o, s.ghost[0], an) || captures(s.pac, o, s.ghost[1], bn)) {
                    v += w;
                } else if (vprev) {
                    const size_t t = (static_cast<size_t>(o) * n + an) * n + bn;
                    v += w * gamma * vprev[t];
                }
            }
            q[static_cast<size_t>(a + 4 * b)] = v;
        }
    }
}

} // namespace

ImitateConfig imitate_config_from(const KeyValues& kv) {
    ImitateConfig c;
    for (const auto& [key, v] : kv) {
        if (key == "map")
            c.map = v;
        else if (key == "opponent")
            c.opponent = v;
        else if (key == "H")
            c.H = static_cast<int>(cfg_int(key, v));
        else if (key == "gamma")
            c.gamma = cfg_double(key, v);
        else if (key == "seed")
            c.seed = static_cast<uint64_t>(cfg_int(key, v));
        else if (key == "starts")
            c.starts = static_cast<int>(cfg_int(key, v));
        else if (key == "holdout_every")
            c.holdout_every = static_cast<int>(cfg_int(key, v));
        else if (key == "epochs")
            c.epochs = static_cast<int>(cfg_int(key, v));
        else if (key == "batch")
            c.batch = static_cast<int>(cfg_int(key, v));
        else if (key == "lr")
            c.lr = cfg_double(key, v);
        else if (key == "threads")
            c.threads = static_cast<int>(cfg_int(key, v));
        else if (key == "val_file")
            c.val_file = v;
        else if (key == "val_limit")
            c.val_limit = static_cast<int>(cfg_int(key, v));
        else if (key == "eval_seed")
            c.eval_seed = static_cast<uint64_t>(cfg_int(key, v));
        else if (key == "exclude_starts")
            c.exclude_starts = v;
        else if (key == "out_dir")
            c.out_dir = v;
        else if (key == "golden_dir")
            c.golden_dir = v;
        else if (key == "pass_inset")
            c.pass_inset = cfg_double(key, v);
        else if (key == "pass_capture")
            c.pass_capture = cfg_double(key, v);
        else if (key == "obs_dist_plane") {
            if (v != "0" && v != "1")
                throw std::invalid_argument("imitate config: obs_dist_plane must be 0 or 1");
            c.obs_dist_plane = v == "1";
        } else if (key == "obs_egocentric") {
            if (v != "0" && v != "1")
                throw std::invalid_argument("imitate config: obs_egocentric must be 0 or 1");
            c.obs_egocentric = v == "1";
        } else
            throw std::invalid_argument("imitate config: unknown key '" + key + "'");
    }
    if (c.starts < 2 || c.holdout_every < 2 || c.epochs < 0 || c.batch < 1 || c.lr <= 0 ||
        c.threads < 1 || c.H < 1)
        throw std::invalid_argument("imitate config: bad value");
    return c;
}

std::string imitate_config_text(const ImitateConfig& c) {
    std::ostringstream o;
    o << "map=" << c.map << "\nopponent=" << c.opponent << "\nH=" << c.H
      << "\ngamma=" << fmt(c.gamma) << "\nseed=" << c.seed << "\nstarts=" << c.starts
      << "\nholdout_every=" << c.holdout_every << "\nepochs=" << c.epochs << "\nbatch=" << c.batch
      << "\nlr=" << fmt(c.lr) << "\nthreads=" << c.threads << "\nval_file=" << c.val_file
      << "\nval_limit=" << c.val_limit << "\neval_seed=" << c.eval_seed
      << "\nexclude_starts=" << c.exclude_starts << "\nout_dir=" << c.out_dir
      << "\ngolden_dir=" << c.golden_dir << "\npass_inset=" << fmt(c.pass_inset)
      << "\npass_capture=" << fmt(c.pass_capture) << "\n";
    // Only when on, so existing imitation configs keep their canonical text.
    if (c.obs_dist_plane) o << "obs_dist_plane=1\n";
    if (c.obs_egocentric) o << "obs_egocentric=1\n";
    return o.str();
}

ImitateResult run_imitation(const ImitateConfig& cfg, const std::string& labels_path,
                            const std::string& root, bool verbose, const ImitateHooks* hooks) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    ImitateResult res;
    const int k = 2;
    const int H = cfg.H;
    fs::create_directories(cfg.out_dir);

    const Maze m = Maze::load(map_file(cfg.map, root));
    const PacmanSpec ps = parse_pacman_spec(cfg.opponent);
    std::shared_ptr<const ForcedTable> table;
    if (ps.needs_table())
        table = load_or_build_forced_table(
            m, forced_table_golden_path(resolve_path(cfg.golden_dir, root), m), false, cfg.threads);
    auto pac = make_pacman(cfg.opponent, m, table);
    const PacmanModel model = make_pacman_model(cfg.opponent, m, table);
    const std::string p5_hash = table ? table->hash() : "-";

    // Label file checks.
    const DiscFile df(labels_path);
    auto expect = [&](const std::string& key, const std::string& want) {
        if (df.header(key) != want)
            throw std::runtime_error("labels " + labels_path + ": " + key + " is '" +
                                     df.header(key) + "', expected '" + want + "'");
    };
    expect("map_sha256", m.file_sha256());
    expect("k", "2");
    expect("pacman", cfg.opponent);
    expect("p5_hash", p5_hash);
    expect("joint_index", "a0+4*a1");
    if (df.n() != m.n() || df.H() != H)
        throw std::runtime_error("labels: n or H differs from the config");
    if (std::fabs(std::stod(df.header("gamma")) - cfg.gamma) > 1e-12)
        throw std::runtime_error("labels: gamma differs from the config");
    for (int h = 1; h <= H; h++)
        if (std::find(df.stored_h().begin(), df.stored_h().end(), h) == df.stored_h().end())
            throw std::runtime_error("labels: horizon " + std::to_string(h) +
                                     " not stored (run pm_exact --store-h all)");

    // Exclusions and validation starts.
    std::set<StartKey> excluded;
    std::vector<std::pair<std::string, std::string>> ex_files;
    for (const std::string& f : split_list(cfg.exclude_starts)) {
        const StartSet ss = StartSet::load(resolve_path(f, root), m);
        if (ss.k != 2) throw std::invalid_argument("exclude_starts: k must be 2");
        for (const State& s : ss.starts) {
            excluded.insert({s.pac, s.ghost[0], s.ghost[1]});
            excluded.insert({s.pac, s.ghost[1], s.ghost[0]});
        }
        ex_files.emplace_back(f, ss.file_sha256);
    }
    const StartSet val = StartSet::load(resolve_path(cfg.val_file, root), m);
    if (val.k != 2) throw std::invalid_argument("val_file: k must be 2");
    const size_t nval = cfg.val_limit > 0
                            ? std::min(val.starts.size(), static_cast<size_t>(cfg.val_limit))
                            : val.starts.size();

    // ---- Data: run the canonical optimal policy in lockstep over h = H..1.
    struct Traj {
        State s;
        Stream env{0};
        bool active = true, heldout = false, is_val = false, captured = false;
        int T = 0;
    };
    std::vector<Traj> traj;
    for (int i = 0; i < cfg.starts; i++) {
        Traj tj;
        Stream st(stream_key("imitate-starts", cfg.seed, static_cast<uint64_t>(i)));
        do {
            tj.s = sample_start(m, k, st);
        } while (excluded.count({tj.s.pac, tj.s.ghost[0], tj.s.ghost[1]}));
        tj.env = Stream(stream_key("imitate-env", cfg.seed, static_cast<uint64_t>(i)));
        tj.heldout = i % cfg.holdout_every == 0;
        traj.push_back(tj);
        (tj.heldout ? res.heldout_starts : res.train_starts)++;
    }
    for (size_t i = 0; i < nval; i++) {
        Traj tj;
        tj.s = val.starts[i];
        tj.s.t = 0;
        tj.env = Stream(stream_key("eval-ties", cfg.eval_seed, static_cast<uint64_t>(val.ids[i])));
        tj.is_val = true;
        traj.push_back(tj);
    }

    std::vector<Sample> samples;
    std::vector<HeldoutExtra> extras;
    std::vector<uint16_t> mask;
    std::vector<double> vcur, vprev; // V_h and V_{h-1}
    df.read(H, &vcur, nullptr);
    const int n = m.n();
    for (int t = 0; t < H; t++) {
        const int h = H - t;
        df.read(h, nullptr, &mask);
        if (h > 1)
            df.read(h - 1, &vprev, nullptr);
        else
            vprev.clear();
        for (Traj& tj : traj) {
            if (!tj.active) continue;
            const State& s = tj.s;
            const size_t idx = (static_cast<size_t>(s.pac) * n + s.ghost[0]) * n + s.ghost[1];
            const uint16_t mk = mask[idx];
            if (mk == 0)
                throw std::runtime_error("labels: empty optimal set at a non-terminal state");
            const uint16_t j = static_cast<uint16_t>(std::countr_zero(static_cast<unsigned>(mk)));
            if (!tj.is_val) {
                Sample sm;
                sm.s = s;
                sm.joint = j;
                sm.mask = mk;
                if (tj.heldout) {
                    std::array<double, 16> q;
                    joint_values(m, model, s, cfg.gamma, vprev.empty() ? nullptr : vprev.data(), q);
                    HeldoutExtra ex;
                    double qmax = -std::numeric_limits<double>::infinity();
                    for (int x = 0; x < 16; x++) {
                        ex.q[static_cast<size_t>(x)] =
                            static_cast<float>(q[static_cast<size_t>(x)]);
                        if (!std::isnan(q[static_cast<size_t>(x)]))
                            qmax = std::max(qmax, q[static_cast<size_t>(x)]);
                    }
                    ex.v = vcur[idx];
                    res.value_check_max_err =
                        std::max(res.value_check_max_err, std::fabs(qmax - ex.v));
                    sm.heldout = static_cast<int32_t>(extras.size());
                    extras.push_back(ex);
                    res.heldout_states++;
                } else {
                    res.train_states++;
                }
                samples.push_back(sm);
            }
            const int pa = pac->act(m, s, tj.env);
            const int ga[4] = {j & 3, j >> 2, 0, 0};
            const StepResult r = step(m, s, pa, ga, H);
            tj.s = r.next;
            if (r.done) {
                tj.active = false;
                tj.captured = r.captured;
                tj.T = r.next.t;
            }
        }
        std::swap(vcur, vprev);
    }
    {
        int64_t cap = 0, capv = 0, nv = 0;
        double rm = 0;
        for (const Traj& tj : traj) {
            if (tj.is_val) {
                nv++;
                capv += tj.captured;
                rm += std::min(tj.T, H);
            } else {
                cap += tj.captured;
            }
        }
        res.canonical_capture = static_cast<double>(cap) / cfg.starts;
        res.canonical_val_capture = nv ? static_cast<double>(capv) / nv : 0.0;
        res.canonical_val_rmst = nv ? rm / nv : 0.0;
    }
    std::vector<int64_t> train_idx, held_idx;
    for (size_t i = 0; i < samples.size(); i++)
        (samples[i].heldout >= 0 ? held_idx : train_idx).push_back(static_cast<int64_t>(i));
    res.data_seconds = std::chrono::duration<double>(clock::now() - t0).count();
    if (verbose)
        std::fprintf(
            stderr,
            "imitate: %lld train states (%lld starts), %lld held-out states (%lld "
            "starts); canonical capture %.4f (val %.4f, rmst %.2f); value check %.3g; "
            "%.1fs\n",
            static_cast<long long>(res.train_states), static_cast<long long>(res.train_starts),
            static_cast<long long>(res.heldout_states), static_cast<long long>(res.heldout_starts),
            res.canonical_capture, res.canonical_val_capture, res.canonical_val_rmst,
            res.value_check_max_err, res.data_seconds);

    // ---- Training.
    LearnerConfig lc;
    lc.arm = Arm::Shared;
    lc.k = k;
    lc.H = H;
    lc.gamma = cfg.gamma;
    lc.lr = cfg.lr;
    lc.seed = cfg.seed;
    lc.threads = cfg.threads;
    lc.obs_dist_plane = cfg.obs_dist_plane;
    lc.obs_egocentric = cfg.obs_egocentric;
    Learner learner(lc);
    DuelingNet net = learner.online(0);
    torch::optim::Adam opt(net->parameters(), torch::optim::AdamOptions(cfg.lr));

    auto gather = [&](const std::vector<int64_t>& order, size_t from, size_t count,
                      std::vector<State>& st, std::vector<int64_t>& labels) {
        st.clear();
        labels.clear();
        for (size_t i = from; i < from + count; i++) {
            const Sample& sm = samples[static_cast<size_t>(order[i])];
            st.push_back(sm.s);
            labels.push_back(sm.joint & 3);
            labels.push_back(sm.joint >> 2);
        }
    };
    auto logits_of = [&](const ObsBatch& ob) {
        return net->forward(ob.planes, ob.ctx, ob.legal).masked_fill(ob.legal.logical_not(), -1e9);
    };

    std::ofstream log(cfg.out_dir + "/imitate_log.csv");
    log << "epoch,train_loss,train_ghost_acc,heldout_loss,heldout_ghost_acc,heldout_inset,"
           "heldout_regret,seconds\n";
    auto evaluate_heldout = [&](ImitateEpoch& ep) {
        torch::NoGradGuard ng;
        std::vector<State> st;
        std::vector<int64_t> lab;
        double loss_sum = 0, regret = 0;
        int64_t correct = 0, inset = 0;
        const size_t B = 1024;
        for (size_t from = 0; from < held_idx.size(); from += B) {
            const size_t cnt = std::min(B, held_idx.size() - from);
            gather(held_idx, from, cnt, st, lab);
            const ObsBatch ob = encode_batch(m, st.data(), static_cast<int64_t>(cnt), H,
                                             cfg.obs_dist_plane, cfg.obs_egocentric);
            if (hooks && hooks->on_batch)
                hooks->on_batch(true, st.data(), static_cast<int64_t>(cnt), ob);
            const auto lg = logits_of(ob);
            const auto lt = torch::tensor(lab, torch::kInt64);
            loss_sum +=
                torch::nn::functional::cross_entropy(
                    lg, lt, torch::nn::functional::CrossEntropyFuncOptions().reduction(torch::kSum))
                    .item<double>();
            const auto am = lg.argmax(1).contiguous();
            const int64_t* a = am.data_ptr<int64_t>();
            for (size_t b = 0; b < cnt; b++) {
                const Sample& sm = samples[static_cast<size_t>(held_idx[from + b])];
                const int a0 = static_cast<int>(a[2 * b]), a1 = static_cast<int>(a[2 * b + 1]);
                correct += (a0 == (sm.joint & 3)) + (a1 == (sm.joint >> 2));
                const int jg = a0 + 4 * a1;
                inset += (sm.mask >> jg) & 1;
                const HeldoutExtra& ex = extras[static_cast<size_t>(sm.heldout)];
                regret += ex.v - static_cast<double>(ex.q[static_cast<size_t>(jg)]);
            }
        }
        const double ns = static_cast<double>(held_idx.size());
        ep.heldout_loss = loss_sum / (ns * k);
        ep.heldout_ghost_acc = static_cast<double>(correct) / (ns * k);
        ep.heldout_inset = static_cast<double>(inset) / ns;
        ep.heldout_regret = regret / ns;
    };
    auto write_epoch = [&](const ImitateEpoch& ep) {
        log << ep.epoch << "," << fmt6(ep.train_loss) << "," << fmt6(ep.train_ghost_acc) << ","
            << fmt6(ep.heldout_loss) << "," << fmt6(ep.heldout_ghost_acc) << ","
            << fmt6(ep.heldout_inset) << "," << fmt6(ep.heldout_regret) << "," << fmt6(ep.seconds)
            << "\n";
        log.flush();
        if (verbose)
            std::fprintf(stderr,
                         "epoch %d: train loss %.4f acc %.4f | held-out loss %.4f acc %.4f "
                         "in-set %.4f regret %.5f (%.1fs)\n",
                         ep.epoch, ep.train_loss, ep.train_ghost_acc, ep.heldout_loss,
                         ep.heldout_ghost_acc, ep.heldout_inset, ep.heldout_regret, ep.seconds);
    };

    const auto tt = clock::now();
    {
        ImitateEpoch ep0; // untrained network
        evaluate_heldout(ep0);
        write_epoch(ep0);
        res.epochs.push_back(ep0);
    }
    std::vector<int64_t> order = train_idx;
    std::vector<State> st;
    std::vector<int64_t> lab;
    for (int e = 1; e <= cfg.epochs; e++) {
        const auto te = clock::now();
        order = train_idx;
        Stream sh(stream_key("imitate-shuffle", cfg.seed, static_cast<uint64_t>(e)));
        for (size_t i = order.size(); i > 1; i--)
            std::swap(order[i - 1], order[static_cast<size_t>(sh.uniform(i))]);
        double loss_sum = 0;
        int64_t correct = 0;
        for (size_t from = 0; from < order.size(); from += static_cast<size_t>(cfg.batch)) {
            const size_t cnt = std::min(static_cast<size_t>(cfg.batch), order.size() - from);
            gather(order, from, cnt, st, lab);
            const ObsBatch ob = encode_batch(m, st.data(), static_cast<int64_t>(cnt), H,
                                             cfg.obs_dist_plane, cfg.obs_egocentric);
            if (hooks && hooks->on_batch)
                hooks->on_batch(false, st.data(), static_cast<int64_t>(cnt), ob);
            const auto lt = torch::tensor(lab, torch::kInt64);
            opt.zero_grad();
            const auto lg = logits_of(ob);
            const auto loss = torch::nn::functional::cross_entropy(lg, lt);
            loss.backward();
            opt.step();
            loss_sum += loss.item<double>() * static_cast<double>(cnt * k);
            correct += lg.detach().argmax(1).eq(lt).sum().item<int64_t>();
        }
        ImitateEpoch ep;
        ep.epoch = e;
        const double nrows = static_cast<double>(order.size()) * k;
        ep.train_loss = loss_sum / nrows;
        ep.train_ghost_acc = static_cast<double>(correct) / nrows;
        evaluate_heldout(ep);
        ep.seconds = std::chrono::duration<double>(clock::now() - te).count();
        write_epoch(ep);
        res.epochs.push_back(ep);
    }
    res.train_seconds = std::chrono::duration<double>(clock::now() - tt).count();
    learner.sync_target();

    const Provenance prov = provenance(root);
    SnapshotMeta meta;
    meta.commit = prov.summary();
    meta.joint_step = 0;
    meta.updates = 0;
    meta.extra = "H=" + std::to_string(H) + "\nmap=" + m.name() + "\nopponent=" + cfg.opponent +
                 "\nimitation=1\nlabels=" + df.footer_sha256() + "\n" +
                 (cfg.obs_dist_plane ? "obs_dist_plane=1\n" : "") +
                 (cfg.obs_egocentric ? "obs_egocentric=1\n" : "");
    learner.save_snapshot(cfg.out_dir + "/imitation.pt", meta);

    // ---- Execution on the validation starts.
    LearnedEvalPolicy pol(learner, "imitation:shared", "imitation.pt");
    EvalOptions eo;
    eo.H = H;
    eo.eps = 0.0;
    eo.seed = cfg.eval_seed;
    eo.limit = cfg.val_limit;
    eo.p5_hash = p5_hash;
    const EvalResult er = evaluate(m, *pac, pol, val, eo);
    res.val = er.summary;
    {
        std::ofstream f(cfg.out_dir + "/val_episodes.csv");
        f << episode_csv_header() << "\n";
        for (const auto& e : er.episodes)
            f << episode_csv_row(e) << "\n";
    }
    const ImitateEpoch& last = res.epochs.back();
    res.pass = last.heldout_inset >= cfg.pass_inset && res.val.capture_rate >= cfg.pass_capture;
    res.wall_seconds = std::chrono::duration<double>(clock::now() - t0).count();

    std::ofstream f(cfg.out_dir + "/imitate.txt");
    f << "# pm_imitate (gate G2)\n";
    f << "result=" << (res.pass ? "PASS" : "FAIL") << "\n";
    f << "heldout_inset=" << fmt6(last.heldout_inset) << " (pass >= " << cfg.pass_inset << ")\n";
    f << "heldout_regret=" << fmt6(last.heldout_regret) << "\n";
    f << "heldout_ghost_acc=" << fmt6(last.heldout_ghost_acc) << "\n";
    f << "val_capture=" << fmt6(res.val.capture_rate) << " (pass >= " << cfg.pass_capture << ")\n";
    f << "val_rmst=" << fmt6(res.val.rmst) << "\n";
    f << "val_episodes=" << res.val.episodes << "\n";
    f << "canonical_capture_imitation_starts=" << fmt6(res.canonical_capture) << "\n";
    f << "canonical_capture_val=" << fmt6(res.canonical_val_capture) << "\n";
    f << "canonical_rmst_val=" << fmt6(res.canonical_val_rmst) << "\n";
    f << "value_check_max_err=" << res.value_check_max_err << "\n";
    f << "train_starts=" << res.train_starts << "\nheldout_starts=" << res.heldout_starts
      << "\ntrain_states=" << res.train_states << "\nheldout_states=" << res.heldout_states << "\n";
    f << "data_seconds=" << fmt6(res.data_seconds) << "\ntrain_seconds=" << fmt6(res.train_seconds)
      << "\nwall_seconds=" << fmt6(res.wall_seconds) << "\n";
    f << "labels=" << labels_path << "\nlabels_sha256=" << df.footer_sha256() << "\n";
    f << "map_sha256=" << m.file_sha256() << "\np5_table_hash=" << p5_hash << "\n";
    f << "val_file_sha256=" << val.file_sha256 << "\n";
    for (const auto& [name, sha] : ex_files)
        f << "exclude_sha256 " << name << "=" << sha << "\n";
    prov.write(f);
    f << "parameters=" << learner.total_parameters() << "\n";
    f << "# config\n" << imitate_config_text(cfg);
    return res;
}

} // namespace pm
