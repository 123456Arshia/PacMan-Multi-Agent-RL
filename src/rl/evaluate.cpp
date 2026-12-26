#include "evaluate.hpp"

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace pm {

namespace {

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == sep) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

GhostRule parse_rule(const std::string& r) {
    if (r.size() != 2 || r[0] != 'G' || r[1] < '0' || r[1] > '5')
        throw std::invalid_argument("bad heuristic rule '" + r + "' (G0..G5)");
    return static_cast<GhostRule>(r[1] - '0');
}

double parse_eps(const std::string& s) {
    size_t pos = 0;
    const double v = std::stod(s, &pos);
    if (pos != s.size() || !(v >= 0.0 && v <= 1.0))
        throw std::invalid_argument("bad eps '" + s + "'");
    return v;
}

int opposite(int dir) {
    return dir ^ 1; // UP<->DOWN, LEFT<->RIGHT
}

// Positions of a state packed into one 64-bit key (cells < 2^12, up to 4 ghosts).
uint64_t position_key(const State& s) {
    uint64_t key = static_cast<uint64_t>(s.pac);
    for (int j = 0; j < s.k; j++)
        key = (key << 12) | static_cast<uint64_t>(s.ghost[j]);
    return key;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Policies

HeuristicEvalPolicy::HeuristicEvalPolicy(GhostRule rule, double fixed_eps)
    : rule_(rule), fixed_eps_(fixed_eps), base_(std::make_shared<HeuristicTeam>(rule)) {}

void HeuristicEvalPolicy::act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
                              std::vector<float>* q) {
    const double e = fixed_eps_ >= 0.0 ? fixed_eps_ : eps;
    if (!team_ || team_eps_ != e) {
        team_ = std::make_unique<EpsilonTeam>(base_, e);
        team_eps_ = e;
    }
    team_->act(m, s, stream, out);
    if (q) q->clear();
}

std::string HeuristicEvalPolicy::name() const {
    std::string n = "heuristic:G" + std::to_string(static_cast<int>(rule_));
    if (fixed_eps_ >= 0.0) {
        char buf[32];
        std::snprintf(buf, sizeof buf, ":%g", fixed_eps_);
        n += buf;
    }
    return n;
}

LearnedEvalPolicy::LearnedEvalPolicy(Learner& learner, std::string name, std::string checkpoint)
    : learner_(learner), name_(std::move(name)), checkpoint_(std::move(checkpoint)) {}

void LearnedEvalPolicy::act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
                            std::vector<float>* q) {
    std::array<std::array<float, 4>, 4> qv{};
    const std::array<int, 4> a = learner_.act(m, s, eps, stream, q ? &qv : nullptr);
    for (int i = 0; i < s.k; i++)
        out[i] = a[static_cast<size_t>(i)];
    if (q) {
        q->clear();
        for (int i = 0; i < s.k; i++)
            for (int d = 0; d < 4; d++)
                q->push_back(qv[static_cast<size_t>(i)][static_cast<size_t>(d)]);
        if (learner_.arm() == Arm::VDN) {
            float tot = 0.0f;
            for (int i = 0; i < s.k; i++)
                tot += qv[static_cast<size_t>(i)][static_cast<size_t>(a[static_cast<size_t>(i)])];
            q->push_back(tot);
        }
    }
}

std::unique_ptr<EvalPolicy> make_eval_policy(const std::string& spec, int k, int H, int threads) {
    const size_t colon = spec.find(':');
    if (colon == std::string::npos) throw std::invalid_argument("bad policy spec '" + spec + "'");
    const std::string kind = spec.substr(0, colon), rest = spec.substr(colon + 1);
    if (kind == "heuristic") {
        const auto parts = split(rest, ':');
        if (parts.size() == 1) return std::make_unique<HeuristicEvalPolicy>(parse_rule(parts[0]));
        if (parts.size() == 2)
            return std::make_unique<HeuristicEvalPolicy>(parse_rule(parts[0]), parse_eps(parts[1]));
        throw std::invalid_argument("bad heuristic spec '" + spec + "'");
    }
    if (kind == "untrained") {
        // untrained:<arm>[:<seed>][:dist][:ego], seed 0 when omitted (ARCHITECTURE.md gives
        // untrained:ARM); ":dist" requests the 7-plane observation (obs_dist_plane=1), ":ego" the
        // egocentric one (obs_egocentric=1). The two flags may come in either order, each once.
        auto parts = split(rest, ':');
        bool dist = false, ego = false;
        while (parts.size() >= 2 && (parts.back() == "dist" || parts.back() == "ego")) {
            bool& flag = parts.back() == "dist" ? dist : ego;
            if (flag) throw std::invalid_argument("bad spec '" + spec + "' (repeated flag)");
            flag = true;
            parts.pop_back();
        }
        if (parts.size() == 1) parts.push_back("0");
        if (parts.size() != 2 || parts[1].empty() ||
            parts[1].find_first_not_of("0123456789") != std::string::npos)
            throw std::invalid_argument("bad spec '" + spec + "'");
        LearnerConfig cfg;
        cfg.arm = parse_arm(parts[0]);
        cfg.k = k;
        cfg.H = H;
        cfg.seed = std::stoull(parts[1]);
        cfg.threads = threads;
        cfg.obs_dist_plane = dist;
        cfg.obs_egocentric = ego;
        auto l = std::make_unique<Learner>(cfg);
        const std::string name = "untrained:" + std::string(arm_name(cfg.arm)) + ":" + parts[1] +
                                 (dist ? ":dist" : "") + (ego ? ":ego" : "");
        return std::make_unique<OwningLearnedPolicy>(std::move(l), name, "untrained");
    }
    if (kind == "snapshot") {
        const SnapshotMeta meta = read_snapshot_meta(rest);
        if (meta.k != k)
            throw std::runtime_error("snapshot " + rest + " has k=" + std::to_string(meta.k) +
                                     ", the start set has k=" + std::to_string(k));
        // The snapshot's horizon (recorded by the trainer as "H=<H>" in extra) must match.
        std::istringstream ex(meta.extra);
        std::string line;
        while (std::getline(ex, line))
            if (line.rfind("H=", 0) == 0 && std::stoi(line.substr(2)) != H)
                throw std::runtime_error("snapshot " + rest + " was trained with " + line +
                                         ", evaluation uses H=" + std::to_string(H));
        LearnerConfig cfg;
        cfg.arm = parse_arm(meta.arm);
        cfg.k = k;
        cfg.H = H;
        cfg.threads = threads;
        // 6 or 7 observation planes, allocentric or egocentric, as the snapshot was written
        // (obs_spec).
        cfg.obs_dist_plane = snapshot_obs_dist_plane(meta);
        cfg.obs_egocentric = snapshot_obs_egocentric(meta);
        // Network variant (width, fc, max combine), as the snapshot was written; the defaults
        // for every snapshot of the registered network.
        cfg.net_width = static_cast<int>(meta.net_width);
        cfg.net_fc = static_cast<int>(meta.net_fc);
        cfg.combine_max = meta.combine == "max";
        cfg.adv_scale = meta.adv_scale;
        auto l = std::make_unique<Learner>(cfg);
        l->load_snapshot(rest);
        const std::string ckpt =
            std::filesystem::path(rest).filename().string() + "@" + std::to_string(meta.joint_step);
        return std::make_unique<OwningLearnedPolicy>(std::move(l), "snapshot:" + meta.arm, ckpt);
    }
    throw std::invalid_argument("unknown policy kind '" + kind + "'");
}

// ---------------------------------------------------------------------------------------------
// Measures

std::string start_parity(const Maze& m, const State& s) {
    std::string p;
    for (int j = 0; j < s.k; j++)
        p.push_back(m.bipartite() ? static_cast<char>('0' + m.dist(s.pac, s.ghost[j]) % 2) : '-');
    return p;
}

EpisodeMeasures episode_measures(const Maze& m, const std::vector<State>& states,
                                 const std::vector<int>& pac_actions,
                                 const std::vector<std::array<int, kMaxGhosts>>& ghost_actions,
                                 bool captured, CaptureType /*type*/) {
    EpisodeMeasures r;
    const size_t T = pac_actions.size();
    if (states.size() != T + 1 || ghost_actions.size() != T || T == 0)
        throw std::invalid_argument("episode_measures: inconsistent sizes");
    const int k = states[0].k;

    // Bunching over the post-step states s_1..s_T.
    if (k >= 2) {
        long bunched = 0;
        for (size_t t = 1; t <= T; t++) {
            const State& s = states[t];
            bool b = false;
            for (int i = 0; i < k && !b; i++)
                for (int j = i + 1; j < k && !b; j++)
                    b = s.ghost[i] == s.ghost[j];
            bunched += b;
        }
        r.bunching = static_cast<double>(bunched) / static_cast<double>(T);
    }

    if (!captured) {
        std::unordered_set<uint64_t> seen;
        for (const State& s : states)
            if (!seen.insert(position_key(s)).second) {
                r.cycle = true;
                break;
            }
        return r;
    }

    // Capture step: s = s_{T-1} -> s' = s_T.
    const State& s = states[T - 1];
    const int pa = pac_actions[T - 1];
    const int pn = m.neighbor(s.pac, pa);
    int c = -1;
    for (int j = 0; j < k && c < 0; j++) {
        const int gn = m.neighbor(s.ghost[j], ghost_actions[T - 1][static_cast<size_t>(j)]);
        if (captures(s.pac, pn, s.ghost[j], gn)) c = j;
    }
    if (c >= 0) {
        // Pac-Man's last non-STAY move (from -> to) up to and including the capture step.
        int last_dir = -1, from = -1, to = -1;
        for (size_t t = T; t-- > 0;) {
            if (pac_actions[t] != STAY) {
                last_dir = pac_actions[t];
                from = states[t].pac;
                to = m.neighbor(from, last_dir);
                break;
            }
        }
        const int gc = s.ghost[c],
                  gcn = m.neighbor(gc, ghost_actions[T - 1][static_cast<size_t>(c)]);
        const bool by_swap = gcn != pn && gcn == s.pac && gc == pn;
        const bool head_on =
            by_swap ||
            (last_dir >= 0 && ghost_actions[T - 1][static_cast<size_t>(c)] == opposite(last_dir));
        bool behind = false;
        if (last_dir >= 0)
            for (int j = 0; j < k && !behind; j++) {
                if (j == c) continue;
                const int g = s.ghost[j];
                behind = m.dist(g, s.pac) <= 5 && m.dist(g, from) < m.dist(g, to);
            }
        r.interception = head_on && behind;
    }

    // Sandwich in the last 5 pre-capture states.
    const size_t lo = T >= 5 ? T - 5 : 0;
    for (size_t t = lo; t < T && !r.sandwich; t++) {
        const State& x = states[t];
        for (int i = 0; i < k && !r.sandwich; i++)
            for (int j = i + 1; j < k && !r.sandwich; j++) {
                const int di = m.dist(x.ghost[i], x.pac), dj = m.dist(x.pac, x.ghost[j]);
                r.sandwich = di > 0 && dj > 0 && di + dj == m.dist(x.ghost[i], x.ghost[j]);
            }
    }
    return r;
}

// ---------------------------------------------------------------------------------------------
// Episodes

const char* capture_type_name(CaptureType t) {
    switch (t) {
    case CaptureType::SameCell:
        return "same";
    case CaptureType::Swap:
        return "swap";
    default:
        return "none";
    }
}

EpisodeRecord run_eval_episode(const Maze& m, PacmanPolicy& pac, EvalPolicy& ghosts,
                               const State& start, int start_id, const EvalOptions& opt,
                               Trace* trace) {
    const uint64_t key = stream_key("eval-ties", opt.seed, static_cast<uint64_t>(start_id));
    Stream rng(key);
    const double eps = ghosts.fixed_eps() >= 0.0 ? ghosts.fixed_eps() : opt.eps;
    State s = start;
    s.t = 0;
    if (trace) {
        *trace = Trace{};
        trace->run_id = opt.run_id;
        trace->policy = ghosts.name();
        trace->checkpoint = ghosts.checkpoint();
        trace->map = m.name();
        trace->map_sha256 = m.file_sha256();
        trace->p5_hash = opt.p5_hash;
        trace->k = s.k;
        trace->H = opt.H;
        trace->start_id = start_id;
        trace->start = s;
        trace->eval_eps = eps;
        trace->rng_key = key;
    }
    std::vector<State> states{s};
    std::vector<int> pac_actions;
    std::vector<std::array<int, kMaxGhosts>> ghost_actions;
    std::vector<float> q;
    EpisodeRecord e;
    e.start_id = start_id;
    e.parity = start_parity(m, s);
    while (true) {
        const int pa = pac.act(m, s, rng);
        std::array<int, kMaxGhosts> ga{0, 0, 0, 0};
        ghosts.act(m, s, eps, rng, ga.data(), trace ? &q : nullptr);
        const StepResult r = step(m, s, pa, ga.data(), opt.H);
        if (trace) {
            TraceStep ts;
            ts.s = s;
            ts.a_pac = pa;
            for (int j = 0; j < s.k; j++) {
                ts.a_ghost[static_cast<size_t>(j)] = ga[static_cast<size_t>(j)];
                ts.mask_ghost[static_cast<size_t>(j)] = ghost_legal(m, s.ghost[j]);
            }
            ts.q = q;
            ts.reward = r.reward;
            ts.shaping = 0.0;
            trace->steps.push_back(std::move(ts));
        }
        pac_actions.push_back(pa);
        ghost_actions.push_back(ga);
        s = r.next;
        states.push_back(s);
        if (r.done) {
            e.captured = r.captured;
            e.T = s.t;
            e.type = r.type;
            if (trace) {
                trace->end = r.captured ? EndReason::Captured : EndReason::Timeout;
                trace->end_step = s.t;
                trace->end_type = r.type;
            }
            break;
        }
    }
    const EpisodeMeasures em =
        episode_measures(m, states, pac_actions, ghost_actions, e.captured, e.type);
    e.cycle = em.cycle;
    e.interception = em.interception;
    e.sandwich = em.sandwich;
    e.bunching = em.bunching;
    return e;
}

EvalSummary summarize(const std::vector<EpisodeRecord>& eps, int H) {
    EvalSummary s;
    s.episodes = static_cast<int>(eps.size());
    std::vector<int> Ts;
    double rmst = 0.0, bunch = 0.0;
    for (const EpisodeRecord& e : eps) {
        rmst += std::min(e.T, H);
        bunch += e.bunching;
        if (e.captured) {
            s.captures++;
            Ts.push_back(e.T);
            s.same_cell += e.type == CaptureType::SameCell;
            s.swap += e.type == CaptureType::Swap;
            s.interceptions += e.interception;
            s.sandwiches += e.sandwich;
        } else {
            s.timeouts++;
            s.cycles += e.cycle;
        }
    }
    if (s.episodes > 0) {
        s.capture_rate = static_cast<double>(s.captures) / s.episodes;
        s.rmst = rmst / s.episodes;
        s.bunching = bunch / s.episodes;
    }
    if (s.timeouts > 0) s.cycle_frac = static_cast<double>(s.cycles) / s.timeouts;
    if (!Ts.empty()) {
        std::sort(Ts.begin(), Ts.end());
        const size_t c = Ts.size();
        s.median_T = c % 2 ? Ts[c / 2] : 0.5 * (Ts[c / 2 - 1] + Ts[c / 2]);
    }
    return s;
}

EvalResult evaluate(const Maze& m, PacmanPolicy& pac, EvalPolicy& ghosts, const StartSet& starts,
                    const EvalOptions& opt) {
    EvalResult res;
    size_t count = starts.starts.size();
    if (opt.limit > 0) count = std::min(count, static_cast<size_t>(opt.limit));
    if (!opt.trace_dir.empty()) std::filesystem::create_directories(opt.trace_dir);
    for (size_t i = 0; i < count; i++) {
        const int id = starts.ids[i];
        const bool want_trace =
            !opt.trace_dir.empty() &&
            (opt.trace_ids.empty() ||
             std::find(opt.trace_ids.begin(), opt.trace_ids.end(), id) != opt.trace_ids.end());
        Trace tr;
        res.episodes.push_back(run_eval_episode(m, pac, ghosts, starts.starts[i], id, opt,
                                                want_trace ? &tr : nullptr));
        if (want_trace) write_trace(opt.trace_dir + "/trace_" + std::to_string(id) + ".txt", m, tr);
    }
    res.summary = summarize(res.episodes, opt.H);
    return res;
}

const char* episode_csv_header() {
    return "start_id,parity,captured,T,type,cycle,interception,sandwich,bunching";
}

std::string episode_csv_row(const EpisodeRecord& e) {
    char buf[160];
    std::snprintf(buf, sizeof buf, "%d,%s,%d,%d,%s,%d,%d,%d,%.6f", e.start_id, e.parity.c_str(),
                  e.captured ? 1 : 0, e.T, capture_type_name(e.type), e.cycle ? 1 : 0,
                  e.interception ? 1 : 0, e.sandwich ? 1 : 0, e.bunching);
    return buf;
}

} // namespace pm
