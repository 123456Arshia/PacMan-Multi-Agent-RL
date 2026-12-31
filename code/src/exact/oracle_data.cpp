#include "oracle_data.hpp"

#include "opponents.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace pm {

OracleSample make_oracle_sample(const OracleContext& c, const State& s, int kind, bool heldout,
                                int t) {
    const JointEval e = c.eval(s);
    if (e.T >= kSimInf) throw std::invalid_argument("make_oracle_sample: state not forced");
    OracleSample o;
    o.p = static_cast<uint16_t>(s.pac);
    o.g0 = static_cast<uint16_t>(s.ghost[0]);
    o.g1 = static_cast<uint16_t>(s.ghost[1]);
    o.T = static_cast<uint16_t>(e.T);
    o.optimal = e.optimal;
    o.legal = e.legal;
    o.kind = static_cast<uint8_t>(kind);
    o.heldout = heldout ? 1 : 0;
    o.t = static_cast<uint8_t>(t);
    for (int j = 0; j < 16; j++) {
        if (e.worst[j] < 0)
            o.regret[j] = kRegretIllegal;
        else if (e.worst[j] >= kSimInf)
            o.regret[j] = kRegretInf;
        else
            o.regret[j] = static_cast<uint8_t>(std::min<int>(e.regret(j), kRegretCap));
    }
    return o;
}

int oracle_act(const OracleContext& c, const State& s, Stream& rng, bool* forced) {
    const JointEval e = c.eval(s);
    const uint16_t set = e.optimal ? e.optimal : e.legal;
    if (forced) *forced = e.optimal != 0;
    int opts[16], no = 0;
    for (int j = 0; j < 16; j++)
        if (set >> j & 1) opts[no++] = j;
    return opts[rng.uniform(static_cast<uint64_t>(no))];
}

RolloutResult oracle_rollout(const OracleContext& c, PacmanPolicy& pac, const State& start, int H,
                             Stream& rng, std::vector<State>* visited) {
    State s = start;
    s.t = 0;
    RolloutResult r;
    while (true) {
        if (visited) visited->push_back(s);
        const int pa = pac.act(c.m, s, rng);
        bool forced = true;
        const int j = oracle_act(c, s, rng, &forced);
        if (!forced) r.left_forced = true;
        const int ga[2] = {j & 3, j >> 2};
        const StepResult sr = step(c.m, s, pa, ga, H);
        s = sr.next;
        if (sr.done) {
            r.captured = sr.captured;
            r.T = sr.captured ? s.t : H;
            return r;
        }
    }
}

namespace {

std::array<int, 3> pos_key(int p, int a, int b) {
    if (a > b) std::swap(a, b);
    return {p, a, b};
}

} // namespace

OracleDataset generate_oracle_dataset(const OracleContext& c, const OracleDataConfig& cfg,
                                      const std::vector<StartSet>& excluded) {
    const Maze& m = c.m;
    if (cfg.H < 1 || cfg.H > 256) throw std::invalid_argument("oracle dataset: H out of range");
    if (cfg.traj_evaders.empty()) throw std::invalid_argument("oracle dataset: no evader");
    OracleDataset d;
    d.map_name = m.name();
    d.map_sha256 = m.file_sha256();
    d.labels = c.t.evader();
    d.H = cfg.H;
    d.seed = cfg.seed;
    d.n = m.n();
    for (size_t i = 0; i < cfg.traj_evaders.size(); i++)
        d.traj_evaders += (i ? "," : "") + cfg.traj_evaders[i];

    std::set<std::array<int, 3>> excl;
    for (const StartSet& ss : excluded)
        for (const State& s : ss.starts)
            if (s.k == 2) excl.insert(pos_key(s.pac, s.ghost[0], s.ghost[1]));

    std::vector<std::unique_ptr<PacmanPolicy>> evaders;
    for (const std::string& spec : cfg.traj_evaders)
        evaders.push_back(make_pacman(spec, m, c.w));

    const std::string name = m.name();
    auto is_heldout = [&](uint64_t i) {
        return cfg.holdout_every > 0 && i % static_cast<uint64_t>(cfg.holdout_every) == 0;
    };
    auto time_of = [&](uint64_t sample_index) {
        Stream st(stream_key("imit-t-" + name, cfg.seed, sample_index));
        return static_cast<int>(st.uniform(static_cast<uint64_t>(cfg.H)));
    };

    // Trajectory states.
    std::vector<State> visited;
    for (uint64_t i = 0; static_cast<int>(d.samples.size()) < cfg.traj_states; i++) {
        Stream ss(stream_key("imit-traj-start-" + name, cfg.seed, i));
        State s0;
        long tries = 0;
        do {
            if (++tries > 1000000)
                throw std::runtime_error("oracle dataset: no forced protocol-R start on " + name);
            s0 = sample_start(m, 2, ss);
        } while (excl.count(pos_key(s0.pac, s0.ghost[0], s0.ghost[1])) ||
                 c.t.at(s0) == SimTable::kNotForced);
        Stream env(stream_key("imit-traj-env-" + name, cfg.seed, i));
        visited.clear();
        const RolloutResult r =
            oracle_rollout(c, *evaders[i % evaders.size()], s0, cfg.H, env, &visited);
        const bool ho = is_heldout(i);
        d.traj_starts++;
        d.traj_heldout_starts += ho;
        d.traj_left_forced += r.left_forced;
        d.traj_timeouts += !r.captured;
        for (const State& s : visited) {
            if (static_cast<int>(d.samples.size()) >= cfg.traj_states) break;
            if (c.t.at(s) == SimTable::kNotForced) continue; // only outside the guarantee
            d.samples.push_back(
                make_oracle_sample(c, s, 0, ho, time_of(d.samples.size())));
        }
    }
    // Uniform states.
    const uint64_t n = static_cast<uint64_t>(m.n());
    for (uint64_t i = 0; i < static_cast<uint64_t>(cfg.unif_states); i++) {
        Stream st(stream_key("imit-unif-" + name, cfg.seed, i));
        State s;
        s.k = 2;
        long tries = 0;
        do {
            if (++tries > 100000000)
                throw std::runtime_error("oracle dataset: no forced state on " + name);
            s.pac = static_cast<int>(st.uniform(n));
            s.ghost[0] = static_cast<int>(st.uniform(n));
            s.ghost[1] = static_cast<int>(st.uniform(n));
        } while (s.pac == s.ghost[0] || s.pac == s.ghost[1] ||
                 c.t.at(s) == SimTable::kNotForced);
        d.samples.push_back(make_oracle_sample(c, s, 1, is_heldout(i), time_of(d.samples.size())));
    }
    // Held-out states must not be trained on: a held-out draw whose position is also a training
    // sample is marked kHeldoutSeen. It stays in the file (never trained on, reported as its own
    // subset), so the strict held-out set is clean and nothing is hidden.
    std::set<std::array<int, 3>> trained;
    for (const OracleSample& o : d.samples)
        if (!o.heldout) trained.insert(pos_key(o.p, o.g0, o.g1));
    for (OracleSample& o : d.samples) {
        if (o.heldout && trained.count(pos_key(o.p, o.g0, o.g1))) {
            o.heldout = kHeldoutSeen;
            d.heldout_seen++;
        }
    }
    return d;
}

void OracleDataset::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << "pm-imitds-v2\n"
      << "map " << map_name << "\n"
      << "map_sha256 " << map_sha256 << "\n"
      << "n " << n << "\n"
      << "labels " << evader_set_name(labels) << "\n"
      << "solver " << kSimTableSolver << "\n"
      << "H " << H << "\n"
      << "seed " << seed << "\n"
      << "traj_evaders " << traj_evaders << "\n"
      << "traj_starts " << traj_starts << "\n"
      << "traj_heldout_starts " << traj_heldout_starts << "\n"
      << "traj_left_forced " << traj_left_forced << "\n"
      << "traj_timeouts " << traj_timeouts << "\n"
      << "heldout_seen " << heldout_seen << "\n"
      << "samples " << samples.size() << "\n"
      << "end\n";
    f.write(reinterpret_cast<const char*>(samples.data()),
            static_cast<std::streamsize>(samples.size() * sizeof(OracleSample)));
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

OracleDataset OracleDataset::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::string line;
    if (!std::getline(f, line) || line != "pm-imitds-v2")
        throw std::runtime_error(path + ": not a pm-imitds-v2 file");
    OracleDataset d;
    size_t count = 0;
    bool have_count = false, ended = false;
    while (std::getline(f, line)) {
        if (line == "end") {
            ended = true;
            break;
        }
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        if (key == "map")
            ls >> d.map_name;
        else if (key == "map_sha256")
            ls >> d.map_sha256;
        else if (key == "n")
            ls >> d.n;
        else if (key == "labels") {
            std::string v;
            ls >> v;
            d.labels = parse_evader_set(v);
        } else if (key == "solver") {
            std::string v;
            ls >> v;
            if (v != kSimTableSolver) throw std::runtime_error(path + ": solver " + v);
        } else if (key == "H")
            ls >> d.H;
        else if (key == "seed")
            ls >> d.seed;
        else if (key == "traj_evaders")
            ls >> d.traj_evaders;
        else if (key == "traj_starts")
            ls >> d.traj_starts;
        else if (key == "traj_heldout_starts")
            ls >> d.traj_heldout_starts;
        else if (key == "traj_left_forced")
            ls >> d.traj_left_forced;
        else if (key == "traj_timeouts")
            ls >> d.traj_timeouts;
        else if (key == "heldout_seen")
            ls >> d.heldout_seen;
        else if (key == "samples") {
            ls >> count;
            have_count = true;
        } else
            throw std::runtime_error(path + ": unknown header key " + key);
        if (ls.fail()) throw std::runtime_error(path + ": bad header line: " + line);
    }
    if (!ended || !have_count) throw std::runtime_error(path + ": incomplete header");
    d.samples.resize(count);
    f.read(reinterpret_cast<char*>(d.samples.data()),
           static_cast<std::streamsize>(count * sizeof(OracleSample)));
    if (f.gcount() != static_cast<std::streamsize>(count * sizeof(OracleSample)))
        throw std::runtime_error(path + ": truncated");
    return d;
}

} // namespace pm
