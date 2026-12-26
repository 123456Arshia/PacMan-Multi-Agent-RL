#include "trainer.hpp"

#include "calibrate.hpp"
#include "evaluate.hpp"
#include "exact/opponents.hpp"
#include "exact/sim_table.hpp"
#include "oracle_imit.hpp"
#include "replay.hpp"
#include "shaping.hpp"
#include "sim/sha256.hpp"
#include "sim/startset.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace pm {

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------------------------
// key=value configuration

namespace {

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

int64_t to_i64(const std::string& key, const std::string& v) {
    size_t pos = 0;
    long long x = 0;
    try {
        // Accept integer-valued scientific notation such as 3e5.
        if (v.find_first_of("eE.") != std::string::npos) {
            const double d = std::stod(v, &pos);
            if (pos != v.size() || d != std::floor(d) || std::fabs(d) > 9e18) throw 0;
            return static_cast<int64_t>(d);
        }
        x = std::stoll(v, &pos);
    } catch (...) {
        pos = std::string::npos;
    }
    if (pos != v.size())
        throw std::invalid_argument("config: bad integer for " + key + ": '" + v + "'");
    return x;
}

uint64_t to_u64(const std::string& key, const std::string& v) {
    size_t pos = 0;
    unsigned long long x = 0;
    try {
        x = std::stoull(v, &pos);
    } catch (...) {
        pos = std::string::npos;
    }
    if (pos != v.size() || v.empty() || v[0] == '-')
        throw std::invalid_argument("config: bad unsigned integer for " + key + ": '" + v + "'");
    return x;
}

double to_double(const std::string& key, const std::string& v) {
    size_t pos = 0;
    double x = 0;
    try {
        x = std::stod(v, &pos);
    } catch (...) {
        pos = std::string::npos;
    }
    if (pos != v.size() || !std::isfinite(x))
        throw std::invalid_argument("config: bad number for " + key + ": '" + v + "'");
    return x;
}

bool to_bool(const std::string& key, const std::string& v) {
    if (v == "1" || v == "true" || v == "yes") return true;
    if (v == "0" || v == "false" || v == "no") return false;
    throw std::invalid_argument("config: bad boolean for " + key + ": '" + v + "'");
}

// Shortest representation that round-trips.
std::string fmt(double v) {
    char buf[64];
    const auto r = std::to_chars(buf, buf + sizeof buf, v);
    return std::string(buf, r.ptr);
}

std::string fmt9(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.9g", v);
    return buf;
}

std::vector<std::string> split_list(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
        if (!trim(tok).empty()) out.push_back(trim(tok));
    return out;
}

std::string now_string() {
    const std::time_t t = std::time(nullptr);
    char buf[64];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
    return buf;
}

std::string cpu_model() {
    std::ifstream f("/proc/cpuinfo");
    std::string line;
    while (std::getline(f, line))
        if (line.rfind("model name", 0) == 0) {
            const size_t c = line.find(':');
            if (c != std::string::npos) return trim(line.substr(c + 1));
        }
    return "unknown";
}

} // namespace

KeyValues parse_key_values(const std::string& text, const std::string& what) {
    KeyValues kv;
    std::istringstream in(text);
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        lineno++;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim(line);
        if (line.empty()) continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos)
            throw std::invalid_argument(what + ":" + std::to_string(lineno) +
                                        ": expected key=value");
        const std::string key = trim(line.substr(0, eq));
        if (key.empty())
            throw std::invalid_argument(what + ":" + std::to_string(lineno) + ": empty key");
        kv[key] = trim(line.substr(eq + 1));
    }
    return kv;
}

KeyValues load_key_values(const std::string& path) {
    return parse_key_values(read_file(path), path);
}

void apply_overrides(KeyValues& kv, const std::vector<std::string>& overrides) {
    for (const std::string& o : overrides) {
        const KeyValues one = parse_key_values(o, "override");
        for (const auto& [k, v] : one)
            kv[k] = v;
    }
}

std::string resolve_path(const std::string& path, const std::string& root) {
    if (path.empty()) return path;
    const fs::path p(path);
    if (p.is_absolute() || fs::exists(p) || root.empty()) return path;
    return (fs::path(root) / p).string();
}

std::string map_file(const std::string& map, const std::string& root) {
    if (map.find('/') != std::string::npos || map.ends_with(".txt")) return resolve_path(map, root);
    return (fs::path(root) / "maps" / (map + ".txt")).string();
}

TrainConfig train_config_from(const KeyValues& kv) {
    TrainConfig c;
    for (const auto& [key, v] : kv) {
        if (key == "map")
            c.map = v;
        else if (key == "opponent")
            c.opponent = v;
        else if (key == "k")
            c.k = static_cast<int>(to_i64(key, v));
        else if (key == "H")
            c.H = static_cast<int>(to_i64(key, v));
        else if (key == "gamma")
            c.gamma = to_double(key, v);
        else if (key == "arm")
            c.arm = arm_name(parse_arm(v));
        else if (key == "seed")
            c.seed = to_u64(key, v);
        else if (key == "lr")
            c.lr = to_double(key, v);
        else if (key == "grad_clip")
            c.grad_clip = to_double(key, v);
        else if (key == "steps")
            c.steps = to_i64(key, v);
        else if (key == "batch")
            c.batch = static_cast<int>(to_i64(key, v));
        else if (key == "replay")
            c.replay = to_i64(key, v);
        else if (key == "warmup")
            c.warmup = to_i64(key, v);
        else if (key == "update_every")
            c.update_every = to_i64(key, v);
        else if (key == "target_every")
            c.target_every = to_i64(key, v);
        else if (key == "nstep")
            c.nstep = static_cast<int>(to_i64(key, v));
        else if (key == "eps_start")
            c.eps_start = to_double(key, v);
        else if (key == "eps_end")
            c.eps_end = to_double(key, v);
        else if (key == "eps_steps")
            c.eps_steps = to_i64(key, v);
        else if (key == "val_every")
            c.val_every = to_i64(key, v);
        else if (key == "val_file")
            c.val_file = v;
        else if (key == "val_limit")
            c.val_limit = static_cast<int>(to_i64(key, v));
        else if (key == "val_eps")
            c.val_eps = to_double(key, v);
        else if (key == "eval_seed")
            c.eval_seed = to_u64(key, v);
        else if (key == "exclude_starts")
            c.exclude_starts = v;
        else if (key == "log_every")
            c.log_every = to_i64(key, v);
        else if (key == "div_lo")
            c.div_lo = to_double(key, v);
        else if (key == "div_hi")
            c.div_hi = to_double(key, v);
        else if (key == "div_patience")
            c.div_patience = to_i64(key, v);
        else if (key == "div_hard")
            c.div_hard = to_double(key, v);
        else if (key == "out_dir")
            c.out_dir = v;
        else if (key == "golden_dir")
            c.golden_dir = v;
        else if (key == "threads")
            c.threads = static_cast<int>(to_i64(key, v));
        else if (key == "snapshots")
            c.snapshots = to_bool(key, v);
        else if (key == "maps_file")
            c.maps_file = v;
        else if (key == "opponent_mix")
            c.opponent_mix = v;
        else if (key == "opponent_schedule")
            c.opponent_schedule = v;
        else if (key == "val_set")
            c.val_set = v;
        else if (key == "table_threads")
            c.table_threads = static_cast<int>(to_i64(key, v));
        else if (key == "shaping_coef")
            c.shaping_coef = to_double(key, v);
        else if (key == "shaping_potential")
            c.shaping_potential = v;
        else if (key == "sight_coef")
            c.sight_coef = to_double(key, v);
        else if (key == "sight_bonus")
            c.sight_bonus = to_double(key, v);
        else if (key == "obs_dist_plane")
            c.obs_dist_plane = to_bool(key, v);
        else if (key == "obs_egocentric")
            c.obs_egocentric = to_bool(key, v);
        else if (key == "net_width")
            c.net_width = static_cast<int>(to_i64(key, v));
        else if (key == "net_fc")
            c.net_fc = static_cast<int>(to_i64(key, v));
        else if (key == "combine")
            c.combine = v;
        else if (key == "adv_scale")
            c.adv_scale = to_double(key, v);
        else if (key == "init")
            c.init = v;
        else if (key == "warmup_eps")
            c.warmup_eps = to_double(key, v);
        else if (key == "calibrate")
            c.calibrate = to_bool(key, v);
        else if (key == "calib_beta")
            c.calib_beta = v;
        else if (key == "freeze_trunk")
            c.freeze_trunk = to_bool(key, v);
        else if (key == "snap_at")
            c.snap_at = v;
        else if (key == "target")
            c.target = v;
        else if (key == "tables")
            c.tables = v;
        else if (key == "behavior")
            c.behavior = v;
        else if (key == "td_log")
            c.td_log = to_bool(key, v);
        else if (key == "ckpt_every")
            c.ckpt_every = to_i64(key, v);
        else
            throw std::invalid_argument("config: unknown key '" + key + "'");
    }
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::invalid_argument(std::string("config: ") + what);
    };
    need(c.k >= 1 && c.k <= kMaxGhosts, "k must be in 1..4");
    need(c.H >= 1, "H must be >= 1");
    need(c.gamma >= 0.0 && c.gamma <= 1.0, "gamma must be in [0, 1]");
    need(c.lr >= 0.0, "lr must be >= 0");
    need(c.steps >= 1, "steps must be >= 1");
    need(c.batch >= 1, "batch must be >= 1");
    need(c.replay >= 1, "replay must be >= 1");
    need(c.warmup >= 0, "warmup must be >= 0");
    need(c.update_every >= 1, "update_every must be >= 1");
    need(c.target_every >= 1, "target_every must be >= 1");
    need(c.nstep >= 1 && c.nstep <= c.H, "nstep must be in 1..H");
    need(c.eps_start >= 0 && c.eps_start <= 1 && c.eps_end >= 0 && c.eps_end <= 1,
         "eps_start/eps_end must be in [0, 1]");
    need(c.eps_steps >= 1, "eps_steps must be >= 1");
    need(c.val_every >= 0, "val_every must be >= 0");
    need(c.val_eps >= 0 && c.val_eps <= 1, "val_eps must be in [0, 1]");
    need(c.log_every >= 1, "log_every must be >= 1");
    need(c.threads >= 1, "threads must be >= 1");
    need(c.table_threads >= 0, "table_threads must be >= 0");
    need(!c.out_dir.empty(), "out_dir must be set");
    need(c.shaping_coef >= 0.0, "shaping_coef must be >= 0 (0 = no shaping)");
    parse_shaping_potential(c.shaping_potential); // throws on an unknown potential
    need(c.sight_coef >= 0.0, "sight_coef must be >= 0 (0 = no sight potential)");
    need(c.sight_bonus >= 0.0, "sight_bonus must be >= 0 (0 = no sight bonus)");
    parse_pacman_spec(c.opponent);                                   // throws on a bad spec
    if (!c.opponent_mix.empty()) parse_opponent_mix(c.opponent_mix); // throws on a bad mix
    need(c.opponent_mix.empty() || c.opponent_schedule.empty(),
         "opponent_mix and opponent_schedule are mutually exclusive (a one-segment schedule "
         "'0=<mix>' is opponent_mix=<mix>)");
    if (!c.opponent_schedule.empty()) parse_opponent_schedule(c.opponent_schedule); // throws
    // Opt-in keys of results/rlinit/PROTOCOL.md.
    need(c.net_width >= 1 && c.net_width <= 16, "net_width must be in 1..16");
    need(c.net_fc >= 8 && c.net_fc <= 4096, "net_fc must be in 8..4096");
    need(c.combine == "mean" || c.combine == "max", "combine must be mean or max");
    need(c.adv_scale > 0.0, "adv_scale must be > 0");
    need(c.warmup_eps >= 0.0 && c.warmup_eps <= 1.0, "warmup_eps must be in [0, 1]");
    need(c.target == "td" || c.target == "oracle", "target must be td or oracle");
    need(c.target != "oracle" || (!c.tables.empty() && c.arm == "vdn" && c.k == 2),
         "target=oracle needs tables=DIR, arm=vdn and k=2");
    need(!c.calibrate || (c.combine == "max" && c.arm != "independent" && c.warmup > 0),
         "calibrate=1 needs combine=max, arm vdn or shared, and warmup > 0");
    need(c.calib_beta == "ls" || c.calib_beta == "floor", "calib_beta must be ls or floor");
    need(c.init.empty() || c.arm != "independent", "init needs arm vdn or shared");
    need(c.behavior.empty() || c.k == 2, "behavior needs k=2");
    need(c.ckpt_every >= 0, "ckpt_every must be >= 0");
    need(c.ckpt_every == 0 || (c.val_every == 0 && c.opponent_schedule.empty()),
         "ckpt_every needs val_every=0 and no opponent_schedule");
    parse_snap_at(c.snap_at); // throws on a bad list
    return c;
}

std::string train_config_text(const TrainConfig& c) {
    std::ostringstream o;
    o << "map=" << c.map << "\n"
      << "opponent=" << c.opponent << "\n"
      << "k=" << c.k << "\n"
      << "H=" << c.H << "\n"
      << "gamma=" << fmt(c.gamma) << "\n"
      << "arm=" << c.arm << "\n"
      << "seed=" << c.seed << "\n"
      << "lr=" << fmt(c.lr) << "\n"
      << "grad_clip=" << fmt(c.grad_clip) << "\n"
      << "steps=" << c.steps << "\n"
      << "batch=" << c.batch << "\n"
      << "replay=" << c.replay << "\n"
      << "warmup=" << c.warmup << "\n"
      << "update_every=" << c.update_every << "\n"
      << "target_every=" << c.target_every << "\n"
      << "nstep=" << c.nstep << "\n"
      << "eps_start=" << fmt(c.eps_start) << "\n"
      << "eps_end=" << fmt(c.eps_end) << "\n"
      << "eps_steps=" << c.eps_steps << "\n"
      << "val_every=" << c.val_every << "\n"
      << "val_file=" << c.val_file << "\n"
      << "val_limit=" << c.val_limit << "\n"
      << "val_eps=" << fmt(c.val_eps) << "\n"
      << "eval_seed=" << c.eval_seed << "\n"
      << "exclude_starts=" << c.exclude_starts << "\n"
      << "log_every=" << c.log_every << "\n"
      << "div_lo=" << fmt(c.div_lo) << "\n"
      << "div_hi=" << fmt(c.div_hi) << "\n"
      << "div_patience=" << c.div_patience << "\n"
      << "div_hard=" << fmt(c.div_hard) << "\n"
      << "out_dir=" << c.out_dir << "\n"
      << "golden_dir=" << c.golden_dir << "\n"
      << "threads=" << c.threads << "\n"
      << "snapshots=" << (c.snapshots ? 1 : 0) << "\n"
      << "shaping_coef=" << fmt(c.shaping_coef) << "\n"
      << "shaping_potential=" << c.shaping_potential << "\n"
      << "obs_dist_plane=" << (c.obs_dist_plane ? 1 : 0) << "\n";
    // Multi-map keys only when set, so single-map configs keep their canonical text.
    if (!c.maps_file.empty()) o << "maps_file=" << c.maps_file << "\n";
    if (!c.opponent_mix.empty()) o << "opponent_mix=" << c.opponent_mix << "\n";
    if (!c.opponent_schedule.empty()) o << "opponent_schedule=" << c.opponent_schedule << "\n";
    if (!c.val_set.empty()) o << "val_set=" << c.val_set << "\n";
    if (c.table_threads != 0) o << "table_threads=" << c.table_threads << "\n";
    // Only when on, so existing configs keep their canonical text (run.txt).
    if (c.obs_egocentric) o << "obs_egocentric=1\n";
    if (c.sight_coef > 0.0) o << "sight_coef=" << fmt(c.sight_coef) << "\n";
    if (c.sight_bonus > 0.0) o << "sight_bonus=" << fmt(c.sight_bonus) << "\n";
    // Opt-in keys of results/rlinit/PROTOCOL.md, only when set.
    if (c.net_width != 1) o << "net_width=" << c.net_width << "\n";
    if (c.net_fc != 64) o << "net_fc=" << c.net_fc << "\n";
    if (c.combine != "mean") o << "combine=" << c.combine << "\n";
    if (c.adv_scale != 1.0) o << "adv_scale=" << fmt(c.adv_scale) << "\n";
    if (!c.init.empty()) o << "init=" << c.init << "\n";
    if (c.warmup_eps != 1.0) o << "warmup_eps=" << fmt(c.warmup_eps) << "\n";
    if (c.calibrate) o << "calibrate=1\n";
    if (c.calib_beta != "ls") o << "calib_beta=" << c.calib_beta << "\n";
    if (c.freeze_trunk) o << "freeze_trunk=1\n";
    if (!c.snap_at.empty()) o << "snap_at=" << c.snap_at << "\n";
    if (c.target != "td") o << "target=" << c.target << "\n";
    if (!c.tables.empty()) o << "tables=" << c.tables << "\n";
    if (!c.behavior.empty()) o << "behavior=" << c.behavior << "\n";
    if (c.td_log) o << "td_log=1\n";
    if (c.ckpt_every != 0) o << "ckpt_every=" << c.ckpt_every << "\n";
    return o.str();
}

double oracle_joint_value(const Maze& m, const SimTable& t, const ForcedTable* w, const State& s,
                          int joint, int H, double gamma) {
    if (joint < 0 || joint > 15) throw std::invalid_argument("oracle_joint_value: bad joint action");
    const JointEval je = sim_joint_eval(m, t, s, evader_options(m, t.evader(), w, s));
    const int worst = je.worst[static_cast<size_t>(joint)];
    if (worst < 0) throw std::invalid_argument("oracle_joint_value: illegal joint action");
    if (worst >= kSimInf || worst + 1 > H - s.t) return 0.0;
    return std::pow(gamma, worst);
}

std::vector<int64_t> parse_snap_at(const std::string& text) {
    std::set<int64_t> steps;
    for (const std::string& tok : split_list(text)) {
        const int64_t x = to_i64("snap_at", tok);
        if (x < 0) throw std::invalid_argument("config: snap_at steps must be >= 0");
        steps.insert(x);
    }
    return std::vector<int64_t>(steps.begin(), steps.end());
}

double train_epsilon(const TrainConfig& c, int64_t j) {
    if (j < c.warmup) return c.warmup_eps;
    const double f =
        std::min(1.0, static_cast<double>(j - c.warmup) / static_cast<double>(c.eps_steps));
    return c.eps_start + (c.eps_end - c.eps_start) * f;
}

double sight_bonus_bound(const TrainConfig& c) {
    if (c.sight_bonus == 0.0) return 0.0;
    // sum_{j < H} gamma^j: no episode collects more than H bonuses.
    const double G = c.gamma < 1.0 ? (1.0 - std::pow(c.gamma, c.H)) / (1.0 - c.gamma)
                                   : static_cast<double>(c.H);
    return c.sight_bonus * G;
}

// The sight terms are added only when on, so that the bounds of a run without them are the
// expressions (and the doubles) they were before the keys existed.
double div_hi_effective(const TrainConfig& c) {
    const double hi = c.div_hi + c.shaping_coef;
    return c.sight_bonus > 0.0 ? hi + sight_bonus_bound(c) : hi;
}

double div_hard_hi_effective(const TrainConfig& c) {
    const double hi = c.div_hard + c.shaping_coef;
    return c.sight_bonus > 0.0 ? hi + sight_bonus_bound(c) : hi;
}

double div_lo_effective(const TrainConfig& c) {
    return c.sight_coef > 0.0 ? c.div_lo - c.sight_coef : c.div_lo;
}

double div_hard_lo_effective(const TrainConfig& c) {
    return c.sight_coef > 0.0 ? -c.div_hard - c.sight_coef : -c.div_hard;
}

bool diverged(const UpdateStats& st, const TrainConfig& c) {
    return !std::isfinite(st.loss) || !(st.fitted_min >= div_lo_effective(c)) ||
           !(st.fitted_max <= div_hi_effective(c));
}

bool divergence_stop(const UpdateStats& st, const TrainConfig& c, int64_t& streak) {
    if (!std::isfinite(st.loss) || !std::isfinite(st.fitted_min) || !std::isfinite(st.fitted_max))
        return true;
    if (st.fitted_min < div_hard_lo_effective(c) || st.fitted_max > div_hard_hi_effective(c))
        return true;
    streak = diverged(st, c) ? streak + 1 : 0;
    return streak >= c.div_patience;
}

// ---------------------------------------------------------------------------------------------
// Training starts

namespace {

std::array<int, 1 + kMaxGhosts> start_key(const State& s) {
    std::array<int, 1 + kMaxGhosts> k{};
    k.fill(-1);
    k[0] = s.pac;
    for (int j = 0; j < s.k; j++)
        k[static_cast<size_t>(1 + j)] = s.ghost[static_cast<size_t>(j)];
    return k;
}

} // namespace

void StartExclusion::add(const StartSet& set) {
    for (const State& s : set.starts) {
        keys_.insert(start_key(s));
        if (s.k == 2) {
            State sw = s;
            std::swap(sw.ghost[0], sw.ghost[1]);
            keys_.insert(start_key(sw));
        }
    }
}

bool StartExclusion::contains(const State& s) const {
    return !keys_.empty() && keys_.count(start_key(s)) > 0;
}

State draw_training_start(const Maze& m, int k, uint64_t seed, uint64_t episode,
                          const StartExclusion& excluded) {
    Stream st(stream_key("train-starts", seed, episode));
    State s;
    do {
        s = sample_start(m, k, st);
    } while (excluded.contains(s));
    return s;
}

// ---------------------------------------------------------------------------------------------
// Multi-map helpers

namespace {

// The non-blank lines of a list file with '#' comments removed, trimmed.
std::vector<std::string> list_lines(const std::string& path) {
    std::istringstream in(read_file(path));
    std::vector<std::string> out;
    std::string line;
    while (std::getline(in, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        line = trim(line);
        if (!line.empty()) out.push_back(line);
    }
    return out;
}

// The map sha256 named by a start-set file header ("# map <name> sha256 <hex>"); "" if none.
std::string start_file_map_sha(const std::string& path) {
    std::istringstream in(read_file(path));
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("# map ", 0) != 0) continue;
        std::istringstream ls(line);
        std::string hash_mark, map_kw, name, sha_kw, sha;
        ls >> hash_mark >> map_kw >> name >> sha_kw >> sha;
        if (sha_kw == "sha256") return sha;
    }
    return "";
}

// Free cells on the outer frame of the grid (0 for a map with a solid outer wall).
int border_free_cells(const Maze& m) {
    int n = 0;
    for (int r = 0; r < Maze::kRows; r++)
        for (int c = 0; c < Maze::kCols; c++)
            if ((r == 0 || r == Maze::kRows - 1 || c == 0 || c == Maze::kCols - 1) && !m.wall(r, c))
                n++;
    return n;
}

// The mazes of a run (training maps and validation maps), each loaded once (keyed by name and
// file sha256), with their P5 tables (built on first use and kept) and Pac-Man policies (one per
// map and spec; the policies are stateless, all randomness comes from the stream passed to act).
class MapPool {
public:
    MapPool(std::string golden_dir, int threads)
        : golden_dir_(std::move(golden_dir)), threads_(threads) {}

    int add(const std::string& file) {
        Maze m = Maze::load(file);
        for (size_t i = 0; i < slots_.size(); i++)
            if (slots_[i]->maze.file_sha256() == m.file_sha256() &&
                slots_[i]->maze.name() == m.name())
                return static_cast<int>(i);
        slots_.push_back(std::make_unique<Slot>(Slot{file, std::move(m), nullptr, {}}));
        return static_cast<int>(slots_.size() - 1);
    }
    int size() const { return static_cast<int>(slots_.size()); }
    const Maze& maze(int i) const { return slots_.at(static_cast<size_t>(i))->maze; }
    const std::string& file(int i) const { return slots_.at(static_cast<size_t>(i))->file; }
    std::string golden_path(int i) const { return forced_table_golden_path(golden_dir_, maze(i)); }
    bool table_loaded(int i) const { return slots_.at(static_cast<size_t>(i))->table != nullptr; }
    std::string table_hash(int i) const {
        return table_loaded(i) ? slots_[static_cast<size_t>(i)]->table->hash() : "not-loaded";
    }
    std::shared_ptr<const ForcedTable> table(int i) {
        Slot& s = *slots_.at(static_cast<size_t>(i));
        if (!s.table) {
            const auto t0 = std::chrono::steady_clock::now();
            s.table = load_or_build_forced_table(s.maze, golden_path(i), false, threads_);
            table_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        return s.table;
    }
    PacmanPolicy& pacman(int i, const std::string& spec) {
        Slot& s = *slots_.at(static_cast<size_t>(i));
        auto it = s.pacmen.find(spec);
        if (it == s.pacmen.end()) {
            const PacmanSpec ps = parse_pacman_spec(spec);
            auto p = make_pacman(spec, s.maze, ps.needs_table() ? table(i) : nullptr);
            it = s.pacmen.emplace(spec, std::move(p)).first;
        }
        return *it->second;
    }
    int64_t table_bytes() const {
        int64_t b = 0;
        for (const auto& s : slots_)
            if (s->table)
                b += static_cast<int64_t>(s->table->n()) * s->table->n() * s->table->n() * 2;
        return b;
    }
    int tables_loaded() const {
        int c = 0;
        for (const auto& s : slots_)
            c += s->table != nullptr;
        return c;
    }
    double table_seconds = 0.0;

private:
    struct Slot {
        std::string file;
        Maze maze;
        std::shared_ptr<const ForcedTable> table;
        std::map<std::string, std::unique_ptr<PacmanPolicy>> pacmen;
    };
    std::string golden_dir_;
    int threads_;
    std::vector<std::unique_ptr<Slot>> slots_;
};

} // namespace

std::string list_entry_path(const std::string& entry, const std::string& list_file,
                            const std::string& root, bool is_map) {
    const fs::path e(entry);
    if (e.is_absolute()) return entry;
    if (!list_file.empty()) {
        const fs::path beside = fs::path(list_file).parent_path() / e;
        if (fs::exists(beside) && fs::is_regular_file(beside)) return beside.string();
    }
    return is_map ? map_file(entry, root) : resolve_path(entry, root);
}

std::vector<std::string> load_map_list(const std::string& path, const std::string& root) {
    std::vector<std::string> out;
    for (const std::string& l : list_lines(path))
        out.push_back(list_entry_path(l, path, root, true));
    if (out.empty()) throw std::invalid_argument("maps_file " + path + " lists no map");
    return out;
}

std::vector<OpponentWeight> parse_opponent_mix(const std::string& text) {
    std::vector<OpponentWeight> out;
    for (const std::string& item : split_list(text)) {
        const size_t c = item.rfind(':');
        if (c == std::string::npos || c == 0 || c + 1 == item.size())
            throw std::invalid_argument("opponent_mix: entry '" + item +
                                        "' must be <spec>:<weight>");
        OpponentWeight ow;
        ow.spec = trim(item.substr(0, c));
        ow.weight = to_double("opponent_mix", trim(item.substr(c + 1)));
        if (!(ow.weight > 0.0))
            throw std::invalid_argument("opponent_mix: weight of '" + ow.spec + "' must be > 0");
        parse_pacman_spec(ow.spec); // throws on a bad spec
        out.push_back(ow);
    }
    if (out.empty()) throw std::invalid_argument("opponent_mix: empty");
    return out;
}

std::vector<OpponentSegment> parse_opponent_schedule(const std::string& text) {
    std::vector<OpponentSegment> out;
    // getline drops a trailing empty field, so a trailing ';' is checked here.
    if (!trim(text).empty() && trim(text).back() == ';')
        throw std::invalid_argument("opponent_schedule: empty segment in '" + text + "'");
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ';')) {
        item = trim(item);
        if (item.empty())
            throw std::invalid_argument("opponent_schedule: empty segment in '" + text + "'");
        const size_t eq = item.find('=');
        if (eq == std::string::npos)
            throw std::invalid_argument("opponent_schedule: segment '" + item +
                                        "' must be <start_joint_step>=<mix>");
        OpponentSegment seg;
        const std::string start = trim(item.substr(0, eq));
        if (start.empty())
            throw std::invalid_argument("opponent_schedule: segment '" + item +
                                        "' has no start joint step");
        seg.start = to_i64("opponent_schedule start", start);
        if (out.empty() && seg.start != 0)
            throw std::invalid_argument("opponent_schedule: the first segment must start at 0, "
                                        "not " + start);
        if (!out.empty() && seg.start <= out.back().start)
            throw std::invalid_argument("opponent_schedule: segment starts must strictly "
                                        "increase (" + std::to_string(seg.start) + " after " +
                                        std::to_string(out.back().start) + ")");
        const std::string mix = trim(item.substr(eq + 1));
        try {
            seg.mix = parse_opponent_mix(mix);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("opponent_schedule: segment " + std::to_string(out.size()) +
                                        " (start " + std::to_string(seg.start) + "): " + e.what());
        }
        // run.txt prints the mix as one space-separated token, so the whitespace the mix parser
        // accepts around entries and fields is dropped from the stored text (the mix itself is
        // parsed from the text as written, exactly as opponent_mix would parse it).
        for (const char ch : mix)
            if (!std::isspace(static_cast<unsigned char>(ch))) seg.mix_text += ch;
        out.push_back(std::move(seg));
    }
    if (out.empty()) throw std::invalid_argument("opponent_schedule: empty");
    return out;
}

int schedule_segment(const std::vector<OpponentSegment>& schedule, int64_t joint_step) {
    if (schedule.empty()) throw std::invalid_argument("schedule_segment: empty schedule");
    int i = 0;
    while (i + 1 < static_cast<int>(schedule.size()) &&
           schedule[static_cast<size_t>(i + 1)].start <= joint_step)
        i++;
    return i;
}

int draw_train_map(uint64_t seed, uint64_t episode, int num_maps) {
    if (num_maps < 1) throw std::invalid_argument("draw_train_map: no map");
    Stream st(stream_key("train-map", seed, episode));
    return static_cast<int>(st.uniform(static_cast<uint64_t>(num_maps)));
}

int draw_train_opponent(uint64_t seed, uint64_t episode, const std::vector<OpponentWeight>& mix) {
    if (mix.empty()) throw std::invalid_argument("draw_train_opponent: empty mix");
    Stream st(stream_key("train-opp", seed, episode));
    const double u = st.uniform01();
    double total = 0.0;
    for (const auto& o : mix)
        total += o.weight;
    double cum = 0.0;
    for (size_t i = 0; i < mix.size(); i++) {
        cum += mix[i].weight;
        if (u * total < cum) return static_cast<int>(i);
    }
    return static_cast<int>(mix.size() - 1);
}

std::vector<ValSetLine> load_val_set(const std::string& path, const std::string& root) {
    std::vector<ValSetLine> out;
    for (const std::string& l : list_lines(path)) {
        std::istringstream ls(l);
        std::string map, starts, opp, extra;
        ls >> map >> starts >> opp;
        if (opp.empty() || (ls >> extra))
            throw std::invalid_argument("val_set " + path + ": line '" + l +
                                        "' must be '<map file> <start file> <opponent spec>'");
        parse_pacman_spec(opp); // throws on a bad spec
        out.push_back({list_entry_path(map, path, root, true),
                       list_entry_path(starts, path, root, false), opp});
    }
    if (out.empty()) throw std::invalid_argument("val_set " + path + " has no line");
    return out;
}

// ---------------------------------------------------------------------------------------------
// Training

namespace {

struct Window {
    int64_t updates = 0;
    double loss_sum = 0.0;
    double fmin = std::numeric_limits<double>::infinity();
    double fmax = -std::numeric_limits<double>::infinity();
    double fmean_sum = 0.0;
    double grad_max = 0.0;
    double umin = std::numeric_limits<double>::infinity();
    double umax = -std::numeric_limits<double>::infinity();
    double udiff_sum = 0.0;
    int64_t uupdates = 0;
    double td_sum = 0.0, td_abs_sum = 0.0; // td_log.csv
};

// --- checkpoints of resumable runs (ckpt_every) ---
constexpr const char* kCkptFormat = "pm-rl-ckpt-v1";

std::string ar_string(torch::serialize::InputArchive& ar, const char* key) {
    c10::IValue v;
    if (!ar.try_read(key, v) || !v.isString())
        throw std::runtime_error(std::string("checkpoint: missing field ") + key);
    return v.toStringRef();
}

torch::Tensor ar_tensor(torch::serialize::InputArchive& ar, const char* key) {
    torch::Tensor t;
    if (!ar.try_read(key, t))
        throw std::runtime_error(std::string("checkpoint: missing field ") + key);
    return t;
}

torch::Tensor i64_tensor(const std::vector<int64_t>& v) {
    return torch::tensor(v, torch::kInt64).clone();
}
torch::Tensor f64_tensor(const std::vector<double>& v) {
    return torch::tensor(v, torch::kFloat64).clone();
}
std::vector<int64_t> i64_vector(const torch::Tensor& t) {
    const auto c = t.to(torch::kInt64).contiguous();
    return std::vector<int64_t>(c.data_ptr<int64_t>(), c.data_ptr<int64_t>() + c.numel());
}
std::vector<double> f64_vector(const torch::Tensor& t) {
    const auto c = t.to(torch::kFloat64).contiguous();
    return std::vector<double>(c.data_ptr<double>(), c.data_ptr<double>() + c.numel());
}


// One validation target: a start set on a map against an opponent.
struct ValTarget {
    int pool = 0;
    std::string map_file, starts_file, spec;
    StartSet set;
};

} // namespace

std::vector<std::string> run_outputs_in(const std::string& dir) {
    std::vector<std::string> found;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return found;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string name = e.path().filename().string();
        const bool snap = name.rfind("snap_", 0) == 0 && name.size() > 8 &&
                          name.compare(name.size() - 3, 3, ".pt") == 0;
        if (snap || name == "run.txt" || name == "val.csv" || name == "val_detail.csv" ||
            name == "train_log.csv" || name == "FAILED_divergence" || name == "td_log.csv" ||
            name == "calib.txt")
            found.push_back(name);
    }
    std::sort(found.begin(), found.end());
    return found;
}

TrainResult train(const TrainConfig& cfg, const std::string& root, bool verbose, bool overwrite,
                  const TrainHooks* hooks) {
    using clock = std::chrono::steady_clock;
    const auto t_start = clock::now();
    const std::string start_time = now_string();
    TrainResult res;

    // A run restarts from step 0 (plan 6.6), so outputs of an earlier run in out_dir would sit
    // next to this run's files (stale snapshots load silently in pm_eval). Refuse, or remove them.
    const std::vector<std::string> stale = run_outputs_in(cfg.out_dir);
    // Resumable runs (ckpt_every > 0): a start that finds ckpt.pt continues from it. Without a
    // checkpoint the outputs can only be those of a run killed before its first one: start over.
    const bool resumable = cfg.ckpt_every > 0;
    const std::string ckpt_path = cfg.out_dir + "/ckpt.pt";
    const bool resume = resumable && !overwrite && fs::exists(ckpt_path);
    if (!stale.empty() && !resume) {
        if (!overwrite && !resumable)
            throw std::runtime_error("out_dir " + cfg.out_dir + " already holds run outputs (" +
                                     stale.front() + (stale.size() > 1 ? ", ..." : "") +
                                     "); use another out_dir or --overwrite");
        for (const std::string& f : stale)
            fs::remove(fs::path(cfg.out_dir) / f);
        if (verbose)
            std::fprintf(stderr, "removed %zu outputs of an earlier run from %s\n", stale.size(),
                         cfg.out_dir.c_str());
    }
    if (!resume) {
        std::error_code ec;
        fs::remove(ckpt_path, ec);
        fs::remove(imit_prev_checkpoint(ckpt_path), ec);
    }
    fs::create_directories(cfg.out_dir);
    const std::string out = cfg.out_dir;
    if (resumable && !resume) imit_clear_resumes(out);

    // --- maps, opponents, validation targets
    const bool multi_map = !cfg.maps_file.empty();
    const bool sight_on = cfg.sight_coef > 0.0 || cfg.sight_bonus > 0.0;
    const bool scheduled = !cfg.opponent_schedule.empty();
    if (scheduled && !cfg.opponent_mix.empty())
        throw std::invalid_argument("opponent_mix and opponent_schedule are mutually exclusive");
    // A schedule is a per-episode opponent draw as well (the 'train-opp' stream).
    const bool mixed = !cfg.opponent_mix.empty() || scheduled;
    const bool use_val_set = !cfg.val_set.empty();
    const bool legacy = !multi_map && !mixed && !use_val_set;
    MapPool pool(resolve_path(cfg.golden_dir, root),
                 cfg.table_threads > 0 ? cfg.table_threads : cfg.threads);

    std::string maps_path;
    std::vector<int> train_maps; // pool index per training map index
    if (multi_map) {
        maps_path = resolve_path(cfg.maps_file, root);
        for (const std::string& f : load_map_list(maps_path, root)) {
            const int before = pool.size();
            const int idx = pool.add(f);
            if (idx < before)
                throw std::invalid_argument("maps_file " + maps_path + " lists map " + f +
                                            " twice (same name and sha256)");
            train_maps.push_back(idx);
        }
        if (train_maps.size() > std::numeric_limits<uint16_t>::max())
            throw std::invalid_argument("maps_file: too many maps");
    } else {
        train_maps.push_back(pool.add(map_file(cfg.map, root)));
    }
    // With a schedule, opps holds the distinct specs of all segments (order of first appearance;
    // weight unused) and seg_opp[s][i] the opps index of entry i of segment s.
    const std::vector<OpponentSegment> schedule =
        scheduled ? parse_opponent_schedule(cfg.opponent_schedule) : std::vector<OpponentSegment>{};
    std::vector<std::vector<int>> seg_opp;
    std::vector<OpponentWeight> opps;
    if (scheduled) {
        for (const OpponentSegment& seg : schedule) {
            seg_opp.emplace_back();
            for (const OpponentWeight& ow : seg.mix) {
                size_t o = 0;
                while (o < opps.size() && opps[o].spec != ow.spec)
                    o++;
                if (o == opps.size()) opps.push_back({ow.spec, 1.0});
                seg_opp.back().push_back(static_cast<int>(o));
            }
        }
    } else {
        opps = mixed ? parse_opponent_mix(cfg.opponent_mix)
                     : std::vector<OpponentWeight>{{cfg.opponent, 1.0}};
    }
    double opp_total = 0.0;
    for (const auto& o : opps) {
        opp_total += o.weight;
        if (parse_pacman_spec(o.spec).needs_table() && cfg.k != 2)
            throw std::invalid_argument("P5 opponents need k = 2");
    }
    std::vector<const Maze*> train_mazes;
    for (int i : train_maps)
        train_mazes.push_back(&pool.maze(i));

    std::vector<ValTarget> vlines;
    // Resolved even with val_every = 0 (validation off): run.txt records the file and its hash.
    const std::string val_set_path = use_val_set ? resolve_path(cfg.val_set, root) : "";
    if (cfg.val_every > 0) {
        std::vector<ValSetLine> lines;
        if (use_val_set) {
            lines = load_val_set(val_set_path, root);
        } else {
            lines.push_back(
                {map_file(cfg.map, root), resolve_path(cfg.val_file, root), cfg.opponent});
        }
        for (const ValSetLine& l : lines) {
            if (parse_pacman_spec(l.opponent).needs_table() && cfg.k != 2)
                throw std::invalid_argument("P5 opponents need k = 2");
        }
        for (const ValSetLine& l : lines) {
            ValTarget v;
            v.pool = pool.add(l.map);
            v.map_file = l.map;
            v.starts_file = l.starts;
            v.spec = l.opponent;
            vlines.push_back(std::move(v));
        }
    }

    // P5 golden files must exist for every map that meets a P5 opponent (tables load lazily, so
    // a missing file would otherwise stop the run late).
    auto need_golden = [&](int p) {
        const std::string g = pool.golden_path(p);
        if (!fs::exists(g))
            throw std::runtime_error("missing P5 golden file " + g + " for map " + pool.file(p) +
                                     " (build it with pm_ptable --map)");
    };
    for (int p : train_maps)
        for (const auto& o : opps)
            if (parse_pacman_spec(o.spec).needs_table()) need_golden(p);
    for (const ValTarget& v : vlines)
        if (parse_pacman_spec(v.spec).needs_table()) need_golden(v.pool);

    // The single-map opponent is built up front (as the single-map trainer always did).
    PacmanPolicy* pac0 = &pool.pacman(train_maps[0], opps[0].spec);
    const Maze& m0 = pool.maze(train_maps[0]);
    auto p5_hash_of = [&](int p, const std::string& spec) -> std::string {
        return parse_pacman_spec(spec).needs_table() ? pool.table(p)->hash() : "-";
    };
    const std::string p5_hash0 = p5_hash_of(train_maps[0], opps[0].spec);

    for (ValTarget& v : vlines) {
        v.set = StartSet::load(v.starts_file, pool.maze(v.pool));
        if (v.set.k != cfg.k)
            throw std::invalid_argument(
                (use_val_set ? "val_set start file " + v.starts_file : std::string("val_file")) +
                " has k=" + std::to_string(v.set.k) + ", config k=" + std::to_string(cfg.k));
    }

    std::vector<StartExclusion> excluded(train_maps.size());
    std::vector<std::string> excluded_notes; // run.txt lines
    for (const std::string& f : split_list(cfg.exclude_starts)) {
        const std::string p = resolve_path(f, root);
        bool used = false;
        for (size_t t = 0; t < train_maps.size(); t++) {
            const Maze& mt = pool.maze(train_maps[t]);
            // Single map: the file must belong to it (StartSet::load throws otherwise).
            if (multi_map && start_file_map_sha(p) != mt.file_sha256()) continue;
            const StartSet ss = StartSet::load(p, mt);
            if (ss.k != cfg.k)
                throw std::invalid_argument("exclude_starts file " + f +
                                            " has k=" + std::to_string(ss.k));
            excluded[t].add(ss);
            excluded_notes.push_back("exclude_sha256 " + f + "=" + ss.file_sha256 +
                                     (multi_map ? " (training map " + mt.name() + ")" : ""));
            used = true;
        }
        if (!used)
            excluded_notes.push_back("exclude_unused " + f + "=" + sha256_file(p) +
                                     " (names no training map)");
    }

    LearnerConfig lc;
    lc.arm = parse_arm(cfg.arm);
    lc.k = cfg.k;
    lc.H = cfg.H;
    lc.gamma = cfg.gamma;
    lc.lr = cfg.lr;
    lc.grad_clip = cfg.grad_clip;
    lc.nstep = cfg.nstep;
    lc.shaping_coef = cfg.shaping_coef;
    lc.sight_coef = cfg.sight_coef;
    lc.sight_bonus = cfg.sight_bonus;
    lc.obs_dist_plane = cfg.obs_dist_plane;
    lc.obs_egocentric = cfg.obs_egocentric;
    lc.seed = cfg.seed;
    lc.threads = cfg.threads;
    lc.net_width = cfg.net_width;
    lc.net_fc = cfg.net_fc;
    lc.combine_max = cfg.combine == "max";
    lc.adv_scale = cfg.adv_scale;
    lc.freeze_trunk = cfg.freeze_trunk;
    Learner learner(lc);
    std::string init_note;
    if (!cfg.init.empty()) init_note = learner.init_from(resolve_path(cfg.init, root));
    // behavior=PATH: a frozen model chooses every ghost action.
    std::unique_ptr<ImitEvalPolicy> behavior;
    if (!cfg.behavior.empty()) {
        const std::string bp = resolve_path(cfg.behavior, root);
        behavior = std::make_unique<ImitEvalPolicy>(ImitModel::load(bp, cfg.H, cfg.threads),
                                                    "behavior", bp);
        torch::set_num_threads(cfg.threads);
    }
    // target=oracle: the P5 simultaneous-game table of every training map.
    const bool oracle_target = cfg.target == "oracle";
    std::vector<SimTable> sim_tables;
    if (oracle_target) {
        const std::string dir = resolve_path(cfg.tables, root);
        for (int p : train_maps)
            sim_tables.push_back(
                load_or_build_sim_table(pool.maze(p), EvaderSet::P5, dir, pool.table(p).get(),
                                        cfg.table_threads > 0 ? cfg.table_threads : cfg.threads));
    }
    const std::vector<int64_t> snap_steps = parse_snap_at(cfg.snap_at);
    std::string calib_note; // run.txt
    int resumes = 0;
    double train_seconds_prior = 0.0, phase_seconds_prior = 0.0; // earlier sessions (resume)
    Replay replay(cfg.replay, cfg.k);
    const Provenance prov = provenance(root);
    const std::string commit = prov.summary();
    if (!prov.build_matches_source() && verbose)
        std::fprintf(stderr,
                     "warning: the sources under %s changed after this binary was built "
                     "(source digest %s, build %s); run.txt records both\n",
                     root.c_str(), prov.source_digest.c_str(), prov.build_source_digest.c_str());

    res.map_episodes.assign(train_maps.size(), 0);
    res.map_captures.assign(train_maps.size(), 0);
    res.opp_episodes.assign(opps.size(), 0);
    for (const OpponentSegment& seg : schedule) {
        res.segment_episodes.emplace_back(seg.mix.size(), 0);
        res.segment_captures.emplace_back(seg.mix.size(), 0);
    }

    auto write_run_txt = [&](const std::string& status, double wall) {
        std::ofstream f(out + "/run.txt");
        f << "# pm_train run\n";
        f << "status=" << status << "\n";
        if (!res.failure.empty()) f << "failure=" << res.failure << "\n";
        f << "start_time=" << start_time << "\n";
        f << "wall_seconds=" << fmt9(wall) << "\n";
        prov.write(f);
        if (!multi_map && !mixed) {
            f << "map_file=" << map_file(cfg.map, root) << "\n";
            f << "map_sha256=" << m0.file_sha256() << "\n";
            f << "map_cells=" << m0.n() << "\n";
            f << "opponent_version=" << pac0->name() << "\n";
            f << "p5_table_hash=" << p5_hash0 << "\n";
        }
        if (!vlines.empty() && !use_val_set)
            f << "val_file_sha256=" << vlines.front().set.file_sha256 << "\n";
        if (!legacy) {
            if (multi_map)
                f << "maps_file=" << maps_path << " sha256=" << sha256_file(maps_path) << "\n";
            f << "train_maps=" << train_maps.size() << "\n";
            for (size_t t = 0; t < train_maps.size(); t++) {
                const int p = train_maps[t];
                const Maze& mt = pool.maze(p);
                f << "train_map " << t << "=" << pool.file(p) << " name=" << mt.name()
                  << " sha256=" << mt.file_sha256() << " cells=" << mt.n()
                  << " border_free_cells=" << border_free_cells(mt)
                  << " p5_table_hash=" << pool.table_hash(p) << " episodes=" << res.map_episodes[t]
                  << " captures=" << res.map_captures[t] << "\n";
            }
            f << "opponent_mix=" << (mixed && !scheduled ? cfg.opponent_mix : "-") << "\n";
            if (!scheduled) {
                for (size_t o = 0; o < opps.size(); o++)
                    f << "train_opponent " << o << "=" << opps[o].spec
                      << " weight=" << fmt(opps[o].weight)
                      << " probability=" << fmt9(opps[o].weight / opp_total)
                      << " episodes=" << res.opp_episodes[o] << "\n";
            } else {
                // Episodes are counted when they finish, under the segment in force when they
                // began (the segment whose start <= the joint step at which the episode begins);
                // a segment starting at or after the last joint step has none.
                f << "opponent_schedule=" << cfg.opponent_schedule << "\n";
                f << "schedule_segments=" << schedule.size() << "\n";
                for (size_t o = 0; o < opps.size(); o++) {
                    f << "train_opponent " << o << "=" << opps[o].spec << " segments=";
                    bool first = true;
                    for (size_t g = 0; g < schedule.size(); g++)
                        for (int x : seg_opp[g])
                            if (x == static_cast<int>(o)) {
                                f << (first ? "" : ",") << g;
                                first = false;
                                break;
                            }
                    f << " episodes=" << res.opp_episodes[o] << "\n";
                }
                for (size_t g = 0; g < schedule.size(); g++) {
                    const OpponentSegment& seg = schedule[g];
                    int64_t eps_g = 0, caps_g = 0;
                    double total = 0.0;
                    for (size_t i = 0; i < seg.mix.size(); i++) {
                        eps_g += res.segment_episodes[g][i];
                        caps_g += res.segment_captures[g][i];
                        total += seg.mix[i].weight;
                    }
                    f << "schedule_segment " << g << " start=" << seg.start
                      << " end=" << (g + 1 < schedule.size() ? std::to_string(schedule[g + 1].start)
                                                             : std::string("-"))
                      << " mix=" << seg.mix_text << " episodes=" << eps_g
                      << " captures=" << caps_g << "\n";
                    for (size_t i = 0; i < seg.mix.size(); i++)
                        f << "schedule_opponent " << g << "." << i << "=" << seg.mix[i].spec
                          << " weight=" << fmt(seg.mix[i].weight)
                          << " probability=" << fmt9(seg.mix[i].weight / total)
                          << " episodes=" << res.segment_episodes[g][i]
                          << " captures=" << res.segment_captures[g][i] << "\n";
                }
            }
            if (use_val_set) {
                f << "val_set=" << val_set_path << " sha256=" << sha256_file(val_set_path) << "\n";
                for (size_t i = 0; i < vlines.size(); i++) {
                    const ValTarget& v = vlines[i];
                    f << "val_line " << (i + 1) << "=" << v.map_file << " " << v.starts_file << " "
                      << v.spec << " map_sha256=" << pool.maze(v.pool).file_sha256()
                      << " starts_sha256=" << v.set.file_sha256 << " starts=" << v.set.starts.size()
                      << " p5_table_hash=" << pool.table_hash(v.pool) << "\n";
                }
            }
            f << "p5_tables_loaded=" << pool.tables_loaded() << " (" << pool.table_bytes()
              << " bytes, build seconds " << fmt9(pool.table_seconds) << ")\n";
        }
        for (const std::string& n : excluded_notes)
            f << n << "\n";
        if (cfg.shaping_coef > 0.0) {
            f << "shaping=potential-based, Phi(s) = -" << fmt(cfg.shaping_coef)
              << " * mean_i d_bfs(g_i, pac) / diameter(map), Phi(terminal) = 0 (potential "
              << cfg.shaping_potential << "); replay, captures and validation use the true "
              << "reward\n";
            // With a sight key on, reward_divergence_bounds below gives the bounds in force.
            if (!sight_on)
                f << "shaping_divergence_bounds=[" << fmt(cfg.div_lo) << ", "
                  << fmt(div_hi_effective(cfg)) << "] hard [" << fmt(-cfg.div_hard) << ", "
                  << fmt(div_hard_hi_effective(cfg))
                  << "] (div_hi and the upper hard bound widened by shaping_coef: shaped values "
                  << "are Q - Phi(s) with -Phi in [0, shaping_coef])\n";
            for (size_t t = 0; t < train_maps.size(); t++)
                f << "shaping_diameter " << t << "=" << pool.maze(train_maps[t]).diameter() << " ("
                  << pool.maze(train_maps[t]).name() << ")\n";
        } else if (cfg.sight_coef > 0.0) {
            // Not "off": the sight potential goes through the shaping path. A run without
            // sight_coef keeps the plain line below (run.txt as before).
            f << "shaping=bfs term off (shaping_coef=0); the sight potential below is the whole "
              << "potential\n";
        } else {
            f << "shaping=off\n";
        }
        // Sight reward: nothing is written when both keys are 0 (run.txt as before).
        if (cfg.sight_coef > 0.0)
            f << "sight_potential=potential-based (variant A), Phi(s) "
              << (cfg.shaping_coef > 0.0 ? "+= " : "= ") << fmt(cfg.sight_coef)
              << " * (ghosts with line of sight to Pac-Man) / k"
              << (cfg.shaping_coef > 0.0 ? " (added to the bfs term)" : " (no bfs term)")
              << ", Phi(terminal) = 0; policy-preserving; replay, captures and validation use "
              << "the true reward\n";
        if (cfg.sight_bonus > 0.0)
            f << "sight_bonus_reward=per-step team bonus (variant B), r' = r + "
              << fmt(cfg.sight_bonus)
              << " * (ghosts with line of sight to Pac-Man at s') / k for a non-terminal s', 0 "
              << "at CAPTURE and TIMEOUT; NOT potential-based (can change the optimal policy); "
              << "replay, captures and validation use the true reward\n";
        if (sight_on) {
            // Only the clauses of the keys that are on.
            std::string why;
            auto clause = [&why](const std::string& c) { why += (why.empty() ? "" : "; ") + c; };
            if (cfg.sight_coef > 0.0)
                clause("lower bounds lowered by sight_coef: the sight potential is in [0, "
                       "sight_coef] and shaped values are Q - Phi");
            if (cfg.shaping_coef > 0.0)
                clause("upper bounds raised by shaping_coef: the bfs term has -Phi in [0, "
                       "shaping_coef]");
            if (cfg.sight_bonus > 0.0)
                clause("upper bounds raised by sight_bonus * sum_{j<H} gamma^j = " +
                       fmt(sight_bonus_bound(cfg)) + ", the largest bonus return");
            f << "reward_divergence_bounds=[" << fmt(div_lo_effective(cfg)) << ", "
              << fmt(div_hi_effective(cfg)) << "] hard [" << fmt(div_hard_lo_effective(cfg))
              << ", " << fmt(div_hard_hi_effective(cfg)) << "] (" << why << ")\n";
        }
        f << "observation=" << obs_spec_version(cfg.obs_dist_plane, cfg.obs_egocentric)
          << " (obs_dist_plane=" << (cfg.obs_dist_plane ? 1 : 0)
          << (cfg.obs_egocentric ? ", obs_egocentric=1" : "") << ")\n";
        f << "network="
          << net_shape_of(cfg.obs_dist_plane, cfg.net_width, cfg.net_fc, lc.combine_max) << "\n";
        if (!init_note.empty()) f << "init=" << init_note << "\n";
        if (!calib_note.empty()) f << "calibration=" << calib_note << "\n";
        if (lc.combine_max) f << "adv_scale=" << fmt(learner.adv_scale()) << "\n";
        if (behavior) f << "behavior=" << behavior->checkpoint() << " (frozen; chooses every "
                        << "ghost action)\n";
        if (oracle_target)
            f << "target=oracle (exact minimax value of the stored state and joint action, P5 "
              << "sim tables of " << sim_tables.size() << " maps)\n";
        if (resumable) f << "resumes=" << resumes << "\n";
        f << "seeds=run " << cfg.seed << " (train-starts, train-env, explore, replay-sample, "
          << "net-init" << (multi_map ? ", train-map" : "") << (mixed ? ", train-opp" : "")
          << "); eval-ties " << cfg.eval_seed << "\n";
        f << "torch_version=" <<
#ifdef TORCH_VERSION
            TORCH_VERSION
#else
            "unknown"
#endif
          << "\n";
        f << "torch_threads=" << cfg.threads << "\n";
        f << "hardware=" << cpu_model() << ", " << std::thread::hardware_concurrency()
          << " logical CPUs\n";
        f << "networks=" << learner.num_networks() << "\n";
        f << "parameters_per_network=" << learner.parameters_per_network() << "\n";
        f << "online_parameters=" << learner.total_parameters() << "\n";
        f << "target_parameters=" << learner.total_parameters() << "\n";
        f << "replay_bytes=" << replay.bytes() << " ("
          << fmt9(static_cast<double>(replay.bytes()) / 1e6) << " MB)\n";
        f << "joint_steps=" << res.joint_steps << "\n";
        f << "ghost_transitions=" << res.joint_steps * cfg.k << "\n";
        f << "episodes=" << res.episodes << "\n";
        f << "updates=" << res.updates << "\n";
        f << "batch=" << cfg.batch << "\n";
        f << "training_captures=" << res.captures << "\n";
        f << "update_seconds=" << fmt9(res.update_seconds) << " (of which sampling and batch "
          << "encoding " << fmt9(res.batch_seconds) << ")\n";
        f << "act_seconds=" << fmt9(res.act_seconds) << "\n";
        f << "validation_seconds=" << fmt9(res.val_seconds) << "\n";
        f << "steps_per_second_excluding_validation=" << fmt9(res.steps_per_second) << "\n";
        if (resumable || !snap_steps.empty())
            f << "update_phase_steps_per_second=" << fmt9(res.update_phase_steps_per_second)
              << "\n";
        f << "checkpoint_rule=best validation capture rate"
          << (use_val_set ? " (mean over the val_set lines)" : "")
          << " among the evaluations every " << cfg.val_every
          << " joint steps; the final checkpoint is also reported\n";
        f << "# config\n" << train_config_text(cfg);
    };
    // --- resume: the state of the checkpoint (everything the loop below carries)
    Window w;
    std::vector<uint8_t> outcomes(1000, 0);
    int64_t outcome_sum = 0;
    int64_t div_streak = 0; // consecutive updates outside [div_lo, div_hi] (divergence_stop)
    int64_t start_step = 0;
    bool calibrated = false;
    size_t log_lines = 0, td_lines = 0;
    if (resume) {
        bool fell_back = false;
        auto load = [&](const std::string& path) {
            torch::serialize::InputArchive ar;
            ar.load_from(path);
            if (ar_string(ar, "format") != kCkptFormat)
                throw std::runtime_error("checkpoint " + path + ": unknown format");
            if (ar_string(ar, "config") != train_config_text(cfg))
                throw std::invalid_argument(
                    "checkpoint " + path + " was written with another config; use the same "
                    "config (and thread count) or --overwrite");
            const std::vector<int64_t> c = i64_vector(ar_tensor(ar, "counters"));
            const std::vector<double> d = f64_vector(ar_tensor(ar, "doubles"));
            if (c.size() != 12 || d.size() != 16)
                throw std::runtime_error("checkpoint " + path + ": bad state size");
            const auto bytes = ar_tensor(ar, "replay").contiguous();
            if (bytes.numel() % static_cast<int64_t>(sizeof(ReplayEntry)) != 0)
                throw std::runtime_error("checkpoint " + path + ": bad replay size");
            std::vector<ReplayEntry> entries(static_cast<size_t>(bytes.numel()) /
                                             sizeof(ReplayEntry));
            if (!entries.empty())
                std::memcpy(static_cast<void*>(entries.data()), bytes.data_ptr<uint8_t>(),
                            static_cast<size_t>(bytes.numel()));
            const auto oc = ar_tensor(ar, "outcomes").contiguous();
            const std::vector<int64_t> me = i64_vector(ar_tensor(ar, "map_episodes"));
            const std::vector<int64_t> mc = i64_vector(ar_tensor(ar, "map_captures"));
            const std::vector<int64_t> oe = i64_vector(ar_tensor(ar, "opp_episodes"));
            if (oc.numel() != 1000 || me.size() != res.map_episodes.size() ||
                mc.size() != res.map_captures.size() || oe.size() != res.opp_episodes.size())
                throw std::runtime_error("checkpoint " + path + ": bad state size");
            learner.load_state(ar);
            replay.restore(entries, c[0], c[1]);
            res.joint_steps = start_step = c[2];
            res.episodes = c[3];
            res.captures = c[4];
            res.updates = learner.updates();
            div_streak = c[5];
            outcome_sum = c[6];
            log_lines = static_cast<size_t>(c[7]);
            td_lines = static_cast<size_t>(c[8]);
            calibrated = c[9] != 0;
            w.updates = c[10];
            w.uupdates = c[11];
            w.loss_sum = d[0];
            w.fmin = d[1];
            w.fmax = d[2];
            w.fmean_sum = d[3];
            w.grad_max = d[4];
            w.umin = d[5];
            w.umax = d[6];
            w.udiff_sum = d[7];
            w.td_sum = d[8];
            w.td_abs_sum = d[9];
            train_seconds_prior = d[10];
            phase_seconds_prior = d[11];
            res.update_seconds = d[12];
            res.batch_seconds = d[13];
            res.act_seconds = d[14];
            std::copy(oc.data_ptr<uint8_t>(), oc.data_ptr<uint8_t>() + 1000, outcomes.begin());
            res.map_episodes = me;
            res.map_captures = mc;
            res.opp_episodes = oe;
            calib_note = ar_string(ar, "calib_note");
        };
        try {
            load(ckpt_path);
        } catch (const std::invalid_argument&) {
            throw; // another config: never fall back
        } catch (const std::exception& e) {
            const std::string prev = imit_prev_checkpoint(ckpt_path);
            if (!fs::exists(prev)) throw;
            if (verbose)
                std::fprintf(stderr, "checkpoint %s cannot be read (%s); using %s\n",
                             ckpt_path.c_str(), e.what(), prev.c_str());
            load(prev);
            fell_back = true;
        }
        resumes = imit_record_resume(out, "after joint step " + std::to_string(start_step),
                                     fell_back);
        truncate_text_file(out + "/train_log.csv", log_lines);
        if (cfg.td_log) truncate_text_file(out + "/td_log.csv", td_lines);
        std::error_code ec;
        fs::remove(out + "/FAILED_divergence", ec);
        if (verbose)
            std::fprintf(stderr, "resuming %s after joint step %lld (resume %d)\n", out.c_str(),
                         static_cast<long long>(start_step), resumes);
    }
    res.resumes = resumes;
    write_run_txt("RUNNING", 0.0);

    std::ofstream log(out + "/train_log.csv", resume ? std::ios::app : std::ios::trunc);
    if (!resume)
        log << "joint_step,episodes,updates,captures_last1000,episodes_last1000,epsilon,loss,"
               "fitted_min,fitted_max,fitted_mean,grad_norm_max,replay_size,replay_captures,"
               "util_min,util_max,util_slot_diff\n";
    std::ofstream tdlog;
    if (cfg.td_log) {
        tdlog.open(out + "/td_log.csv", resume ? std::ios::app : std::ios::trunc);
        if (!resume) tdlog << "joint_step,updates,td_mean,td_abs_mean\n";
    }
    if (!resume) {
        log_lines = 1;
        td_lines = 1;
    }
    std::ofstream valcsv, valdetail;
    if (cfg.val_every > 0) {
        valcsv.open(out + "/val.csv");
        valcsv << "joint_step,updates,epsilon,episodes,capture_rate,rmst,median_T,cycle_frac,"
                  "snapshot";
        if (use_val_set) {
            for (size_t i = 0; i < vlines.size(); i++)
                valcsv << ",capture_L" << (i + 1);
            valdetail.open(out + "/val_detail.csv");
            valdetail << "joint_step,line,map,map_sha256,starts,opponent,episodes,capture_rate,"
                         "rmst,median_T,cycle_frac\n";
        }
        valcsv << "\n";
    }

    // Episode state.
    State s;
    Stream env(0), explore(0);
    int cur_map = 0, cur_opp = 0; // training map index and opponent index of the episode
    int cur_seg = -1, cur_seg_entry = 0; // opponent_schedule segment and its mix entry
    const Maze* m = train_mazes[0];
    PacmanPolicy* pac = pac0;
    // start_step: the 0-based joint step at which the episode begins (= joint steps done).
    auto begin_episode = [&](int64_t start_step) {
        const uint64_t e = static_cast<uint64_t>(res.episodes);
        if (multi_map) cur_map = draw_train_map(cfg.seed, e, static_cast<int>(train_maps.size()));
        if (scheduled) {
            cur_seg = schedule_segment(schedule, start_step);
            cur_seg_entry =
                draw_train_opponent(cfg.seed, e, schedule[static_cast<size_t>(cur_seg)].mix);
            cur_opp = seg_opp[static_cast<size_t>(cur_seg)][static_cast<size_t>(cur_seg_entry)];
        } else if (mixed) {
            cur_opp = draw_train_opponent(cfg.seed, e, opps);
        }
        m = train_mazes[static_cast<size_t>(cur_map)];
        pac = &pool.pacman(train_maps[static_cast<size_t>(cur_map)],
                           opps[static_cast<size_t>(cur_opp)].spec);
        s = draw_training_start(*m, cfg.k, cfg.seed, e, excluded[static_cast<size_t>(cur_map)]);
        env = Stream(stream_key("train-env", cfg.seed, e));
        explore = Stream(stream_key("explore", cfg.seed, e));
        if (hooks && hooks->on_episode_segment)
            hooks->on_episode_segment(static_cast<int64_t>(e), start_step, cur_seg);
        if (hooks && hooks->on_episode)
            hooks->on_episode(static_cast<int64_t>(e), cur_map, cur_opp, s);
    };
    begin_episode(start_step);

    LearnedEvalPolicy val_policy(learner, std::string("train:") + cfg.arm, "-");
    EvalOptions vopt;
    vopt.H = cfg.H;
    vopt.eps = cfg.val_eps;
    vopt.seed = cfg.eval_seed;
    vopt.limit = cfg.val_limit;
    vopt.p5_hash = p5_hash0;

    std::string map_label = m0.name();
    if (multi_map) {
        map_label = "multi:";
        for (size_t t = 0; t < train_maps.size(); t++)
            map_label += (t ? "," : "") + pool.maze(train_maps[t]).name();
    }
    const std::string opp_label = scheduled ? "schedule:" + cfg.opponent_schedule
                                  : mixed   ? "mix:" + cfg.opponent_mix
                                            : cfg.opponent;

    const bool vdn = lc.arm == Arm::VDN;
    const auto t_loop = clock::now();
    // P5 tables built inside the loop (first use on a map) are not training time.
    const double table_seconds_before_loop = pool.table_seconds;
    double table_seconds_in_val = 0.0;

    auto write_log_row = [&](int64_t j1) {
        const int64_t n_last = std::min<int64_t>(1000, res.episodes);
        log << j1 << "," << res.episodes << "," << res.updates << "," << outcome_sum << ","
            << n_last << "," << fmt9(train_epsilon(cfg, j1 - 1 < 0 ? 0 : j1 - 1)) << ",";
        if (w.updates > 0) {
            log << fmt9(w.loss_sum / static_cast<double>(w.updates)) << "," << fmt9(w.fmin) << ","
                << fmt9(w.fmax) << "," << fmt9(w.fmean_sum / static_cast<double>(w.updates)) << ","
                << fmt9(w.grad_max) << ",";
        } else {
            log << ",,,,,";
        }
        log << replay.size() << "," << replay.captures() << ",";
        if (w.uupdates > 0)
            log << fmt9(w.umin) << "," << fmt9(w.umax) << ","
                << fmt9(w.udiff_sum / static_cast<double>(w.uupdates));
        else
            log << ",,";
        log << "\n";
        log.flush();
        log_lines++;
        if (cfg.td_log) {
            tdlog << j1 << "," << res.updates << ",";
            if (w.updates > 0)
                tdlog << fmt9(w.td_sum / static_cast<double>(w.updates)) << ","
                      << fmt9(w.td_abs_sum / static_cast<double>(w.updates));
            else
                tdlog << ",";
            tdlog << "\n";
            tdlog.flush();
            td_lines++;
        }
        w = Window{};
    };

    // Snapshot of the online network(s) (validation snapshots and snap_at).
    auto save_snapshot = [&](const std::string& name, int64_t j1, double epsilon) {
        SnapshotMeta meta;
        meta.commit = commit;
        meta.joint_step = j1;
        meta.updates = res.updates;
        meta.epsilon = epsilon;
        meta.extra = "H=" + std::to_string(cfg.H) + "\nmap=" + map_label + "\nopponent=" +
                     opp_label + "\nseed=" + std::to_string(cfg.seed) + "\nlr=" + fmt(cfg.lr) +
                     "\n";
        if (cfg.shaping_coef > 0.0)
            meta.extra += "shaping_coef=" + fmt(cfg.shaping_coef) + "\nshaping_potential=" +
                          cfg.shaping_potential + "\n";
        // Sight keys: only when on, so default snapshots keep their extra text.
        if (cfg.sight_coef > 0.0) meta.extra += "sight_coef=" + fmt(cfg.sight_coef) + "\n";
        if (cfg.sight_bonus > 0.0) meta.extra += "sight_bonus=" + fmt(cfg.sight_bonus) + "\n";
        // obs_spec / net_shape already identify the observation; this line makes it visible
        // next to the other settings (only when on, so default snapshots keep their extra text).
        if (cfg.obs_dist_plane) meta.extra += "obs_dist_plane=1\n";
        if (cfg.obs_egocentric) meta.extra += "obs_egocentric=1\n";
        if (!cfg.init.empty()) meta.extra += "init=" + cfg.init + "\n";
        if (cfg.target != "td") meta.extra += "target=" + cfg.target + "\n";
        if (!cfg.behavior.empty()) meta.extra += "behavior=" + cfg.behavior + "\n";
        const std::string path = out + "/" + name;
        if (!resumable) {
            learner.save_snapshot(path, meta);
        } else { // never a half-written snapshot under its final name
            learner.save_snapshot(path + ".tmp", meta);
            sync_rename(path + ".tmp", path);
        }
    };

    // Checkpoint (ckpt_every): everything the loop carries, at an episode end.
    // Time of the loop after the warm-up, without P5 table builds (first use of a map).
    double phase_table0 = pool.table_seconds;
    auto phase_seconds_now = [&](bool in_phase, clock::time_point phase_start) {
        return phase_seconds_prior +
               (in_phase ? std::chrono::duration<double>(clock::now() - phase_start).count() -
                               (pool.table_seconds - phase_table0)
                         : 0.0);
    };
    bool in_phase = false; // the warm-up is over (updates run)
    clock::time_point phase_start = clock::now();
    auto save_checkpoint = [&](int64_t j1) {
        log.flush();
        sync_path(out + "/train_log.csv"); // the rows before their checkpoint
        if (cfg.td_log) {
            tdlog.flush();
            sync_path(out + "/td_log.csv");
        }
        torch::serialize::OutputArchive ar;
        ar.write("format", c10::IValue(std::string(kCkptFormat)));
        ar.write("config", c10::IValue(train_config_text(cfg)));
        ar.write("calib_note", c10::IValue(calib_note));
        learner.save_state(ar);
        const int64_t nbytes = replay.size() * static_cast<int64_t>(sizeof(ReplayEntry));
        torch::Tensor bytes = torch::zeros({nbytes}, torch::kUInt8);
        if (nbytes > 0)
            std::memcpy(bytes.data_ptr<uint8_t>(), static_cast<const void*>(&replay.at(0)),
                        static_cast<size_t>(nbytes));
        ar.write("replay", bytes);
        ar.write("counters",
                 i64_tensor({replay.next(), replay.pushed(), j1, res.episodes, res.captures,
                             div_streak, outcome_sum, static_cast<int64_t>(log_lines),
                             static_cast<int64_t>(td_lines), calibrated ? 1 : 0, w.updates,
                             w.uupdates}));
        const double loop_now = std::chrono::duration<double>(clock::now() - t_loop).count();
        const double train_now = train_seconds_prior + loop_now -
                                 (pool.table_seconds - table_seconds_before_loop);
        ar.write("doubles",
                 f64_tensor({w.loss_sum, w.fmin, w.fmax, w.fmean_sum, w.grad_max, w.umin, w.umax,
                             w.udiff_sum, w.td_sum, w.td_abs_sum, train_now,
                             phase_seconds_now(in_phase, phase_start), res.update_seconds,
                             res.batch_seconds, res.act_seconds, 0.0}));
        torch::Tensor oc = torch::zeros({1000}, torch::kUInt8);
        std::copy(outcomes.begin(), outcomes.end(), oc.data_ptr<uint8_t>());
        ar.write("outcomes", oc);
        ar.write("map_episodes", i64_tensor(res.map_episodes));
        ar.write("map_captures", i64_tensor(res.map_captures));
        ar.write("opp_episodes", i64_tensor(res.opp_episodes));
        ar.save_to(ckpt_path + ".tmp");
        sync_path(ckpt_path + ".tmp");
        if (fs::exists(ckpt_path)) { // keep the checkpoint before this one
            const std::string prev = imit_prev_checkpoint(ckpt_path);
            std::error_code ec;
            fs::remove(prev, ec);
            fs::create_hard_link(ckpt_path, prev, ec);
        }
        sync_rename(ckpt_path + ".tmp", ckpt_path);
    };
    int64_t next_ckpt = resumable ? (start_step / cfg.ckpt_every + 1) * cfg.ckpt_every : 0;
    int ckpts_written = 0;
    if (start_step >= cfg.warmup) in_phase = true;

    for (int64_t j = start_step; j < cfg.steps; j++) {
        const double eps = train_epsilon(cfg, j);
        const int pa = pac->act(*m, s, env);
        const auto ta = clock::now();
        std::array<int, 4> ga{-1, -1, -1, -1};
        if (behavior)
            behavior->act(*m, s, eps, explore, ga.data(), nullptr);
        else
            ga = learner.act(*m, s, eps, explore);
        res.act_seconds += std::chrono::duration<double>(clock::now() - ta).count();
        const StepResult r = step(*m, s, pa, ga.data(), cfg.H);
        replay.push(s, ga.data(), r.reward, r.next, r.done, r.type, cur_map);
        const bool episode_ended = r.done;
        if (r.done) {
            const size_t slot = static_cast<size_t>(res.episodes % 1000);
            outcome_sum += static_cast<int64_t>(r.captured) - outcomes[slot];
            outcomes[slot] = r.captured ? 1 : 0;
            res.captures += r.captured;
            res.map_episodes[static_cast<size_t>(cur_map)]++;
            res.map_captures[static_cast<size_t>(cur_map)] += r.captured;
            res.opp_episodes[static_cast<size_t>(cur_opp)]++;
            if (scheduled) {
                res.segment_episodes[static_cast<size_t>(cur_seg)]
                                    [static_cast<size_t>(cur_seg_entry)]++;
                res.segment_captures[static_cast<size_t>(cur_seg)]
                                    [static_cast<size_t>(cur_seg_entry)] += r.captured;
            }
            res.episodes++;
            begin_episode(j + 1);
        } else {
            s = r.next;
        }
        const int64_t j1 = j + 1;
        res.joint_steps = j1;

        if (j1 == cfg.warmup) {
            // The warm-up is over. calibrate=1: closed-form start values, no gradient step.
            if (cfg.calibrate && !calibrated) {
                const CalibReport cr =
                    calibrate_value_head(learner, train_mazes, replay, cfg.H, cfg.gamma,
                                         1e-3, cfg.calib_beta == "floor");
                calibrated = true;
                {
                    std::ofstream cf(out + "/calib.txt");
                    cf << "# calibration of the value head and adv_scale (src/rl/calibrate.hpp)\n"
                       << cr.text();
                }
                calib_note = "beta " + fmt9(cr.beta) + " (least squares " + fmt9(cr.beta_ls) +
                             "), explained variance fit " + fmt9(cr.r2_fit_used) + " held-out " +
                             fmt9(cr.r2_heldout_used) + ", " + std::to_string(cr.rows) +
                             " rows of " + std::to_string(cr.episodes) + " episodes";
                if (verbose) std::fprintf(stderr, "calibration: %s\n", calib_note.c_str());
                save_snapshot("snap_init.pt", j1, eps);
            }
            in_phase = true;
            phase_start = clock::now();
            phase_table0 = pool.table_seconds;
        }

        if (j1 > cfg.warmup && (j1 - cfg.warmup) % cfg.update_every == 0) {
            const auto tu = clock::now();
            Stream rs(stream_key("replay-sample", cfg.seed, static_cast<uint64_t>(res.updates)));
            const std::vector<int64_t> idx = replay.sample(cfg.batch, rs);
            JointBatch jb = build_batch(train_mazes, replay, idx, cfg.H, learner.nstep_options());
            if (oracle_target) {
                // y of each row: the exact minimax value of its stored state and joint action.
                std::vector<float> y(idx.size());
                for (size_t b = 0; b < idx.size(); b++) {
                    const int mi = replay.map_index(idx[b]);
                    const State st0 = replay.state(idx[b]);
                    const Maze& mz = *train_mazes[static_cast<size_t>(mi)];
                    const SimTable& tb = sim_tables[static_cast<size_t>(mi)];
                    const ReplayEntry& en = replay.at(idx[b]);
                    y[b] = static_cast<float>(oracle_joint_value(
                        mz, tb, pool.table(train_maps[static_cast<size_t>(mi)]).get(), st0,
                        en.act[0] + 4 * en.act[1], cfg.H, cfg.gamma));
                }
                jb.override_target = torch::tensor(y);
            }
            res.batch_seconds += std::chrono::duration<double>(clock::now() - tu).count();
            if (hooks && hooks->on_batch) hooks->on_batch(replay, idx, jb, train_mazes);
            UpdateDebug dbg;
            const UpdateStats st = learner.update(jb, vdn ? &dbg : nullptr);
            res.updates = learner.updates();
            w.updates++;
            w.loss_sum += st.loss;
            w.fmin = std::min(w.fmin, st.fitted_min);
            w.fmax = std::max(w.fmax, st.fitted_max);
            w.fmean_sum += st.fitted_mean;
            w.grad_max = std::max(w.grad_max, st.grad_norm_max);
            w.td_sum += st.td_mean;
            w.td_abs_sum += st.td_abs_mean;
            if (vdn) {
                const auto q = dbg.q_taken;
                w.umin = std::min(w.umin, q.min().item<double>());
                w.umax = std::max(w.umax, q.max().item<double>());
                if (cfg.k >= 2) {
                    w.udiff_sum += (q.select(1, 0) - q.select(1, 1)).mean().item<double>();
                }
                w.uupdates++;
            }
            if (res.updates % cfg.target_every == 0) learner.sync_target();
            res.update_seconds += std::chrono::duration<double>(clock::now() - tu).count();

            if (divergence_stop(st, cfg, div_streak)) {
                char buf[320];
                if (cfg.shaping_coef > 0.0 || cfg.sight_coef > 0.0 || cfg.sight_bonus > 0.0) {
                    // Shaped / sight reward: the bounds in force (div_*_effective). With
                    // shaping_coef alone the lower ones are div_lo and -div_hard as before.
                    std::snprintf(buf, sizeof buf,
                                  "joint step %lld update %lld: loss %.9g fitted min %.9g max %.9g; "
                                  "outside [%g, %g] for %lld consecutive updates (patience %lld) or "
                                  "outside [%g, %g] or not finite",
                                  static_cast<long long>(j1), static_cast<long long>(res.updates),
                                  st.loss, st.fitted_min, st.fitted_max, div_lo_effective(cfg),
                                  div_hi_effective(cfg), static_cast<long long>(div_streak),
                                  static_cast<long long>(cfg.div_patience),
                                  div_hard_lo_effective(cfg), div_hard_hi_effective(cfg));
                } else {
                    // Unshaped: the message of the unshaped trainer, unchanged.
                    std::snprintf(buf, sizeof buf,
                                  "joint step %lld update %lld: loss %.9g fitted min %.9g max %.9g; "
                                  "outside [%g, %g] for %lld consecutive updates (patience %lld) or "
                                  "beyond +-%g or not finite",
                                  static_cast<long long>(j1), static_cast<long long>(res.updates),
                                  st.loss, st.fitted_min, st.fitted_max, cfg.div_lo, cfg.div_hi,
                                  static_cast<long long>(div_streak),
                                  static_cast<long long>(cfg.div_patience), cfg.div_hard);
                }
                res.status = "FAILED_divergence";
                res.failure = buf;
                write_log_row(j1);
                std::ofstream f(out + "/FAILED_divergence");
                f << buf << "\n";
                if (verbose) std::fprintf(stderr, "pm_train: FAILED_divergence: %s\n", buf);
                // With snap_at the last network is kept for the evaluation.
                if (!snap_steps.empty() && cfg.snapshots)
                    save_snapshot("snap_" + std::to_string(j1) + ".pt", j1, eps);
                break;
            }
        }

        if (j1 % cfg.log_every == 0 || j1 == cfg.steps) {
            if (verbose)
                std::fprintf(stderr,
                             "step %lld episodes %lld updates %lld eps %.3f captures/1000 %lld "
                             "loss %s replay_captures %lld\n",
                             static_cast<long long>(j1), static_cast<long long>(res.episodes),
                             static_cast<long long>(res.updates), train_epsilon(cfg, j),
                             static_cast<long long>(outcome_sum),
                             w.updates ? fmt9(w.loss_sum / static_cast<double>(w.updates)).c_str()
                                       : "-",
                             static_cast<long long>(replay.captures()));
            write_log_row(j1);
        }

        if (cfg.val_every > 0 && (j1 % cfg.val_every == 0 || j1 == cfg.steps)) {
            const auto tv = clock::now();
            const double table_seconds_before_val = pool.table_seconds;
            ValRow row;
            row.joint_step = j1;
            row.updates = res.updates;
            row.epsilon = train_epsilon(cfg, j);
            std::vector<EvalSummary> line_sum;
            std::vector<EpisodeRecord> pooled;
            for (const ValTarget& v : vlines) {
                PacmanPolicy& vpac = pool.pacman(v.pool, v.spec);
                vopt.p5_hash = p5_hash_of(v.pool, v.spec);
                const EvalResult er = evaluate(pool.maze(v.pool), vpac, val_policy, v.set, vopt);
                line_sum.push_back(er.summary);
                row.line_capture.push_back(er.summary.capture_rate);
                row.line_rmst.push_back(er.summary.rmst);
                if (use_val_set)
                    pooled.insert(pooled.end(), er.episodes.begin(), er.episodes.end());
            }
            if (!use_val_set) {
                const EvalSummary& sm = line_sum.front();
                row.episodes = sm.episodes;
                row.capture_rate = sm.capture_rate;
                row.rmst = sm.rmst;
                row.median_T = sm.median_T;
                row.cycle_frac = sm.cycle_frac;
            } else {
                const EvalSummary all = summarize(pooled, cfg.H);
                double cap = 0.0, rm = 0.0;
                for (const EvalSummary& sm : line_sum) {
                    cap += sm.capture_rate;
                    rm += sm.rmst;
                }
                row.episodes = all.episodes;
                row.capture_rate = cap / static_cast<double>(line_sum.size());
                row.rmst = rm / static_cast<double>(line_sum.size());
                row.median_T = all.median_T;
                row.cycle_frac = all.cycle_frac;
            }
            if (cfg.snapshots) {
                row.snapshot = "snap_" + std::to_string(j1) + ".pt";
                save_snapshot(row.snapshot, j1, row.epsilon);
            }
            valcsv << row.joint_step << "," << row.updates << "," << fmt9(row.epsilon) << ","
                   << row.episodes << "," << fmt9(row.capture_rate) << "," << fmt9(row.rmst) << ","
                   << fmt9(row.median_T) << "," << fmt9(row.cycle_frac) << "," << row.snapshot;
            if (use_val_set) {
                for (double c : row.line_capture)
                    valcsv << "," << fmt9(c);
                for (size_t i = 0; i < vlines.size(); i++) {
                    const ValTarget& v = vlines[i];
                    const EvalSummary& sm = line_sum[i];
                    valdetail << j1 << "," << (i + 1) << "," << pool.maze(v.pool).name() << ","
                              << pool.maze(v.pool).file_sha256() << ","
                              << fs::path(v.starts_file).filename().string() << "," << v.spec << ","
                              << sm.episodes << "," << fmt9(sm.capture_rate) << "," << fmt9(sm.rmst)
                              << "," << fmt9(sm.median_T) << "," << fmt9(sm.cycle_frac) << "\n";
                }
                valdetail.flush();
            }
            valcsv << "\n";
            valcsv.flush();
            res.val.push_back(row);
            res.val_seconds += std::chrono::duration<double>(clock::now() - tv).count();
            table_seconds_in_val += pool.table_seconds - table_seconds_before_val;
            if (verbose)
                std::fprintf(stderr, "validation step %lld: capture %.4f rmst %.2f (%.1fs)\n",
                             static_cast<long long>(j1), row.capture_rate, row.rmst,
                             std::chrono::duration<double>(clock::now() - tv).count());
        }

        // snap_at: extra snapshots, counted after the warm-up (a step that validation already
        // wrote is not written twice).
        if (cfg.snapshots && j1 >= cfg.warmup &&
            std::binary_search(snap_steps.begin(), snap_steps.end(), j1 - cfg.warmup) &&
            !(cfg.val_every > 0 && (j1 % cfg.val_every == 0 || j1 == cfg.steps)))
            save_snapshot("snap_" + std::to_string(j1) + ".pt", j1, eps);

        if (resumable && episode_ended && j1 >= next_ckpt && j1 < cfg.steps) {
            save_checkpoint(j1);
            next_ckpt = (j1 / cfg.ckpt_every + 1) * cfg.ckpt_every;
            ckpts_written++;
            if (cfg.stop_after_ckpt > 0 && ckpts_written >= cfg.stop_after_ckpt)
                throw TrainStopped("stopped after checkpoint at joint step " +
                                   std::to_string(j1) + " (test hook)");
        }
    }

    const double loop = std::chrono::duration<double>(clock::now() - t_loop).count();
    res.wall_seconds = std::chrono::duration<double>(clock::now() - t_start).count();
    const double table_in_training =
        pool.table_seconds - table_seconds_before_loop - table_seconds_in_val;
    // train_seconds_prior: the loop time of earlier sessions of a resumed run (0 otherwise).
    const double train_time = resumable ? train_seconds_prior + loop - table_in_training
                                        : loop - res.val_seconds - table_in_training;
    res.steps_per_second = train_time > 0 ? static_cast<double>(res.joint_steps) / train_time : 0.0;
    {
        const double ph = phase_seconds_now(in_phase, phase_start);
        const int64_t phase_steps = res.joint_steps - cfg.warmup;
        res.update_phase_steps_per_second =
            ph > 0 && phase_steps > 0 ? static_cast<double>(phase_steps) / ph : 0.0;
    }
    write_run_txt(res.status, res.wall_seconds);
    return res;
}

} // namespace pm
