#include "learner.hpp"

#include <torch/version.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace pm {

const char* arm_name(Arm a) {
    switch (a) {
    case Arm::Independent:
        return "independent";
    case Arm::Shared:
        return "shared";
    case Arm::VDN:
        return "vdn";
    }
    return "?";
}

Arm parse_arm(std::string_view s) {
    std::string l(s);
    std::transform(l.begin(), l.end(), l.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (l == "independent" || l == "iql" || l == "indep") return Arm::Independent;
    if (l == "shared" || l == "shareddqn") return Arm::Shared;
    if (l == "vdn") return Arm::VDN;
    throw std::invalid_argument("unknown arm: " + std::string(s));
}

namespace {

uint64_t net_init_seed(uint64_t seed, int net) {
    Stream st(stream_key("net-init", seed, static_cast<uint64_t>(net)));
    return st.next_u64() >> 32;
}

struct GhostTerms {
    torch::Tensor q_taken;     // [B, m], with grad
    torch::Tensor next_action; // [B, m]
    torch::Tensor next_value;  // [B, m]
};

// Q of the taken actions and the Double-DQN next values for B states with m ghost rows each
// (rows ordered [b][ghost]).
GhostTerms ghost_terms(DuelingNet& online, DuelingNet& target, const ObsBatch& obs,
                       const ObsBatch& next_obs, const torch::Tensor& actions, int64_t B,
                       int64_t m, bool combine_max = false, double beta = 1.0,
                       bool need_next = true) {
    GhostTerms g;
    if (combine_max) {
        // Max combine (opt-in): Q = V + beta (A - max_legal A); a* = legal argmax of the raw
        // advantage of the online network.
        const auto [v, a] = online->streams(obs.planes, obs.ctx);
        const auto q = dueling_combine_max(v, a, obs.legal, beta).view({B, m, 4});
        g.q_taken = q.gather(2, actions.unsqueeze(2)).squeeze(2);
        if (!need_next) return g;
        torch::NoGradGuard ng;
        const auto an = online->streams(next_obs.planes, next_obs.ctx).second;
        const auto a_star = an.masked_fill(next_obs.legal.logical_not(),
                                           -std::numeric_limits<float>::infinity())
                                .argmax(1);
        const auto [vt, at] = target->streams(next_obs.planes, next_obs.ctx);
        const auto q_next_target = dueling_combine_max(vt, at, next_obs.legal, beta);
        g.next_value = q_next_target.gather(1, a_star.unsqueeze(1)).squeeze(1).view({B, m});
        g.next_action = a_star.view({B, m});
        return g;
    }
    const auto q = online->forward(obs.planes, obs.ctx, obs.legal).view({B, m, 4});
    g.q_taken = q.gather(2, actions.unsqueeze(2)).squeeze(2);
    if (!need_next) return g;
    torch::NoGradGuard ng;
    const auto q_next_online = online->forward(next_obs.planes, next_obs.ctx, next_obs.legal);
    const auto masked = q_next_online.masked_fill(next_obs.legal.logical_not(),
                                                  -std::numeric_limits<float>::infinity());
    const auto a_star = masked.argmax(1); // first maximal index on ties
    const auto q_next_target = target->forward(next_obs.planes, next_obs.ctx, next_obs.legal);
    g.next_value = q_next_target.gather(1, a_star.unsqueeze(1)).squeeze(1).view({B, m});
    g.next_action = a_star.view({B, m});
    return g;
}

std::string ivalue_string(torch::serialize::InputArchive& ar, const char* key) {
    c10::IValue v;
    if (!ar.try_read(key, v) || !v.isString())
        throw std::runtime_error(std::string("snapshot: missing field ") + key);
    return v.toStringRef();
}

int64_t ivalue_int(torch::serialize::InputArchive& ar, const char* key) {
    c10::IValue v;
    if (!ar.try_read(key, v) || !v.isInt())
        throw std::runtime_error(std::string("snapshot: missing field ") + key);
    return v.toInt();
}

double ivalue_double(torch::serialize::InputArchive& ar, const char* key) {
    c10::IValue v;
    if (!ar.try_read(key, v) || !v.isDouble())
        throw std::runtime_error(std::string("snapshot: missing field ") + key);
    return v.toDouble();
}

SnapshotMeta read_meta(torch::serialize::InputArchive& ar) {
    SnapshotMeta m;
    m.format = ivalue_string(ar, "format");
    if (m.format != "pm-snapshot-v1")
        throw std::runtime_error("snapshot: unknown format '" + m.format + "'");
    m.obs_spec = ivalue_string(ar, "obs_spec");
    m.net_shape = ivalue_string(ar, "net_shape");
    m.arm = ivalue_string(ar, "arm");
    m.k = ivalue_int(ar, "k");
    m.num_networks = ivalue_int(ar, "num_networks");
    m.torch_version = ivalue_string(ar, "torch_version");
    m.commit = ivalue_string(ar, "commit");
    m.joint_step = ivalue_int(ar, "joint_step");
    m.updates = ivalue_int(ar, "updates");
    m.epsilon = ivalue_double(ar, "epsilon");
    m.extra = ivalue_string(ar, "extra");
    // Network variant: optional fields (absent in every snapshot of the registered network).
    c10::IValue v;
    if (ar.try_read("net_width", v) && v.isInt()) m.net_width = v.toInt();
    if (ar.try_read("net_fc", v) && v.isInt()) m.net_fc = v.toInt();
    if (ar.try_read("combine", v) && v.isString()) m.combine = v.toStringRef();
    if (ar.try_read("adv_scale", v) && v.isDouble()) m.adv_scale = v.toDouble();
    if (m.combine != "mean" && m.combine != "max")
        throw std::runtime_error("snapshot: unknown combine '" + m.combine + "'");
    return m;
}

} // namespace

void write_snapshot(const std::string& path, const SnapshotMeta& meta,
                    const std::vector<DuelingNet>& nets) {
    torch::serialize::OutputArchive ar;
    ar.write("format", c10::IValue(meta.format));
    ar.write("obs_spec", c10::IValue(meta.obs_spec));
    ar.write("net_shape", c10::IValue(meta.net_shape));
    ar.write("arm", c10::IValue(meta.arm));
    ar.write("k", c10::IValue(meta.k));
    ar.write("num_networks", c10::IValue(meta.num_networks));
    ar.write("torch_version", c10::IValue(meta.torch_version));
    ar.write("commit", c10::IValue(meta.commit));
    ar.write("joint_step", c10::IValue(meta.joint_step));
    ar.write("updates", c10::IValue(meta.updates));
    ar.write("epsilon", c10::IValue(meta.epsilon));
    ar.write("extra", c10::IValue(meta.extra));
    if (meta.net_width != 1 || meta.net_fc != 64 || meta.combine != "mean") {
        ar.write("net_width", c10::IValue(meta.net_width));
        ar.write("net_fc", c10::IValue(meta.net_fc));
        ar.write("combine", c10::IValue(meta.combine));
        ar.write("adv_scale", c10::IValue(meta.adv_scale));
    }
    for (size_t i = 0; i < nets.size(); i++) {
        torch::serialize::OutputArchive sub;
        nets[i]->save(sub);
        ar.write("net" + std::to_string(i), sub);
    }
    ar.save_to(path);
}

SnapshotMeta read_snapshot_meta(const std::string& path) {
    torch::serialize::InputArchive ar;
    ar.load_from(path);
    return read_meta(ar);
}

bool snapshot_obs_dist_plane(const SnapshotMeta& meta) {
    if (meta.obs_spec == kObsSpecVersion || meta.obs_spec == kObsSpecVersionEgo) return false;
    if (meta.obs_spec == kObsSpecVersionDist || meta.obs_spec == kObsSpecVersionDistEgo)
        return true;
    throw std::runtime_error("snapshot: unknown observation spec '" + meta.obs_spec + "'");
}

bool snapshot_obs_egocentric(const SnapshotMeta& meta) {
    if (meta.obs_spec == kObsSpecVersion || meta.obs_spec == kObsSpecVersionDist) return false;
    if (meta.obs_spec == kObsSpecVersionEgo || meta.obs_spec == kObsSpecVersionDistEgo) return true;
    throw std::runtime_error("snapshot: unknown observation spec '" + meta.obs_spec + "'");
}

Learner::Learner(const LearnerConfig& cfg) : cfg_(cfg) {
    if (cfg.k < 1 || cfg.k > kMaxGhosts) throw std::invalid_argument("Learner: k out of range");
    if (cfg.H <= 0) throw std::invalid_argument("Learner: H must be positive");
    if (cfg.nstep < 1) throw std::invalid_argument("Learner: nstep must be >= 1");
    if (!(cfg.shaping_coef >= 0.0) || !std::isfinite(cfg.shaping_coef))
        throw std::invalid_argument("Learner: shaping_coef must be finite and >= 0");
    if (!(cfg.sight_coef >= 0.0) || !std::isfinite(cfg.sight_coef))
        throw std::invalid_argument("Learner: sight_coef must be finite and >= 0");
    if (!(cfg.sight_bonus >= 0.0) || !std::isfinite(cfg.sight_bonus))
        throw std::invalid_argument("Learner: sight_bonus must be finite and >= 0");
    if (!(cfg.adv_scale > 0.0) || !std::isfinite(cfg.adv_scale))
        throw std::invalid_argument("Learner: adv_scale must be finite and > 0");
    if (!(cfg.lr >= 0.0)) throw std::invalid_argument("Learner: lr must be >= 0");
    if (cfg.threads > 0) torch::set_num_threads(cfg.threads);
    const int nets = cfg.arm == Arm::Independent ? cfg.k : 1;
    for (int i = 0; i < nets; i++) {
        torch::manual_seed(net_init_seed(cfg.seed, i));
        DuelingNet on(pm::obs_planes(cfg.obs_dist_plane), cfg.net_width, cfg.net_fc);
        DuelingNet tg(pm::obs_planes(cfg.obs_dist_plane), cfg.net_width, cfg.net_fc);
        copy_parameters(*on, *tg);
        for (auto& p : tg->parameters())
            p.set_requires_grad(false);
        if (cfg.freeze_trunk) {
            // Adam and the gradient clip skip parameters without a gradient.
            for (auto* mod : {static_cast<torch::nn::Module*>(on->conv1.get()),
                              static_cast<torch::nn::Module*>(on->conv2.get()),
                              static_cast<torch::nn::Module*>(on->fc.get())})
                for (auto& p : mod->parameters())
                    p.set_requires_grad(false);
        }
        opt_.push_back(std::make_unique<torch::optim::Adam>(on->parameters(),
                                                            torch::optim::AdamOptions(cfg.lr)));
        online_.push_back(on);
        target_.push_back(tg);
    }
}

int64_t Learner::parameters_per_network() const {
    return count_parameters(*online_.front());
}

int64_t Learner::total_parameters() const {
    int64_t s = 0;
    for (const auto& n : online_)
        s += count_parameters(*n);
    return s;
}

int Learner::greedy(const float* q, uint8_t legal) {
    int best = -1;
    for (int a = 0; a < 4; a++) {
        if (!((legal >> a) & 1)) continue;
        if (best < 0 || q[a] > q[best]) best = a;
    }
    if (best < 0) throw std::invalid_argument("Learner::greedy: no legal action");
    return best;
}

torch::Tensor Learner::q_batch(int net, const ObsBatch& ob) {
    DuelingNet& n = online_.at(static_cast<size_t>(net));
    if (!cfg_.combine_max) return n->forward(ob.planes, ob.ctx, ob.legal);
    const auto [v, a] = n->streams(ob.planes, ob.ctx);
    return dueling_combine_max(v, a, ob.legal, cfg_.adv_scale);
}

torch::Tensor Learner::policy_scores(int net, const ObsBatch& ob) {
    DuelingNet& n = online_.at(static_cast<size_t>(net));
    if (!cfg_.combine_max) return n->forward(ob.planes, ob.ctx, ob.legal);
    return n->streams(ob.planes, ob.ctx).second;
}

std::array<std::array<float, 4>, 4> Learner::q_values(const Maze& m, const State& s) {
    if (s.k != cfg_.k) throw std::invalid_argument("Learner::q_values: wrong k");
    torch::NoGradGuard ng;
    std::array<std::array<float, 4>, 4> out{};
    const ObsBatch ob = encode_batch(m, &s, 1, cfg_.H, cfg_.obs_dist_plane, cfg_.obs_egocentric);
    if (cfg_.arm == Arm::Independent) {
        for (int i = 0; i < cfg_.k; i++) {
            const ObsBatch one{ob.planes.narrow(0, i, 1), ob.ctx.narrow(0, i, 1),
                               ob.legal.narrow(0, i, 1)};
            const auto q = q_batch(i, one).contiguous();
            const float* p = q.data_ptr<float>();
            for (int a = 0; a < 4; a++)
                out[static_cast<size_t>(i)][static_cast<size_t>(a)] = p[a];
        }
    } else {
        const auto q = q_batch(0, ob).contiguous();
        const float* p = q.data_ptr<float>();
        for (int i = 0; i < cfg_.k; i++)
            for (int a = 0; a < 4; a++)
                out[static_cast<size_t>(i)][static_cast<size_t>(a)] = p[i * 4 + a];
    }
    return out;
}

std::array<std::array<float, 4>, 4> Learner::act_scores(const Maze& m, const State& s,
                                                        std::array<std::array<float, 4>, 4>* q_out) {
    if (!cfg_.combine_max) {
        const auto q = q_values(m, s);
        if (q_out) *q_out = q;
        return q;
    }
    if (s.k != cfg_.k) throw std::invalid_argument("Learner::act_scores: wrong k");
    torch::NoGradGuard ng;
    std::array<std::array<float, 4>, 4> out{};
    const ObsBatch ob = encode_batch(m, &s, 1, cfg_.H, cfg_.obs_dist_plane, cfg_.obs_egocentric);
    auto fill = [](std::array<std::array<float, 4>, 4>& dst, const torch::Tensor& t, int slot,
                   int row) {
        const auto c = t.contiguous();
        const float* p = c.data_ptr<float>();
        for (int a = 0; a < 4; a++)
            dst[static_cast<size_t>(slot)][static_cast<size_t>(a)] = p[row * 4 + a];
    };
    if (cfg_.arm == Arm::Independent) {
        for (int i = 0; i < cfg_.k; i++) {
            const auto [v, a] = online_[static_cast<size_t>(i)]->streams(ob.planes.narrow(0, i, 1),
                                                                         ob.ctx.narrow(0, i, 1));
            fill(out, a, i, 0);
            if (q_out)
                fill(*q_out,
                     dueling_combine_max(v, a, ob.legal.narrow(0, i, 1), cfg_.adv_scale), i, 0);
        }
    } else {
        const auto [v, a] = online_[0]->streams(ob.planes, ob.ctx);
        torch::Tensor q;
        if (q_out) q = dueling_combine_max(v, a, ob.legal, cfg_.adv_scale);
        for (int i = 0; i < cfg_.k; i++) {
            fill(out, a, i, i);
            if (q_out) fill(*q_out, q, i, i);
        }
    }
    return out;
}

std::array<int, 4> Learner::act(const Maze& m, const State& s, double eps, Stream& stream,
                                std::array<std::array<float, 4>, 4>* q_out) {
    if (s.k != cfg_.k) throw std::invalid_argument("Learner::act: wrong k");
    std::array<int, 4> out{-1, -1, -1, -1};
    std::array<bool, 4> explore{};
    bool any_greedy = false;
    for (int i = 0; i < s.k; i++) {
        const uint8_t legal = ghost_legal(m, s.ghost[i]);
        if (stream.uniform01() < eps) {
            int dirs[4], n = 0;
            for (int a = 0; a < 4; a++)
                if ((legal >> a) & 1) dirs[n++] = a;
            out[i] = dirs[stream.uniform(static_cast<uint64_t>(n))];
            explore[i] = true;
        } else {
            any_greedy = true;
        }
    }
    if (any_greedy || q_out) {
        const auto q = act_scores(m, s, q_out);
        for (int i = 0; i < s.k; i++)
            if (!explore[i]) out[i] = greedy(q[i].data(), ghost_legal(m, s.ghost[i]));
    }
    return out;
}

UpdateStats Learner::update(const JointBatch& jb, UpdateDebug* dbg) {
    if (jb.k != cfg_.k) throw std::invalid_argument("Learner::update: wrong k");
    if (jb.nstep != cfg_.nstep)
        throw std::invalid_argument("Learner::update: batch built with nstep " +
                                    std::to_string(jb.nstep) + ", learner nstep " +
                                    std::to_string(cfg_.nstep));
    if (jb.nstep > 1 && (jb.gamma != cfg_.gamma || !jb.discount.defined()))
        throw std::invalid_argument("Learner::update: n-step batch gamma differs from the learner");
    // The shaping term telescopes against the bootstrap only if both use the same gamma (n = 1
    // included); an unshaped batch is not checked here, so coef = 0 behaves as before.
    if ((jb.shaping_coef != 0.0 || jb.sight_coef != 0.0) && jb.gamma != cfg_.gamma)
        throw std::invalid_argument("Learner::update: shaped batch gamma differs from the learner");
    if (jb.shaping_coef != cfg_.shaping_coef)
        throw std::invalid_argument("Learner::update: batch built with shaping_coef " +
                                    std::to_string(jb.shaping_coef) + ", learner shaping_coef " +
                                    std::to_string(cfg_.shaping_coef));
    if (jb.sight_coef != cfg_.sight_coef || jb.sight_bonus != cfg_.sight_bonus)
        throw std::invalid_argument(
            "Learner::update: batch built with sight_coef " + std::to_string(jb.sight_coef) +
            " sight_bonus " + std::to_string(jb.sight_bonus) + ", learner sight_coef " +
            std::to_string(cfg_.sight_coef) + " sight_bonus " + std::to_string(cfg_.sight_bonus));
    if (jb.obs.planes.size(1) != obs_planes() || jb.next_obs.planes.size(1) != obs_planes())
        throw std::invalid_argument("Learner::update: batch observations have " +
                                    std::to_string(jb.obs.planes.size(1)) +
                                    " planes, the networks take " + std::to_string(obs_planes()) +
                                    " (obs_dist_plane differs)");
    if (jb.egocentric != cfg_.obs_egocentric)
        throw std::invalid_argument(
            std::string("Learner::update: batch observations are ") +
            (jb.egocentric ? "egocentric" : "allocentric") + ", the learner's are " +
            (cfg_.obs_egocentric ? "egocentric" : "allocentric") + " (obs_egocentric differs)");
    const bool override_y = jb.override_target.defined();
    if (override_y && (cfg_.arm != Arm::VDN || jb.override_target.dim() != 1 ||
                       jb.override_target.size(0) != jb.B))
        throw std::invalid_argument("Learner::update: override_target needs the VDN arm and one "
                                    "value per batch row");
    const int64_t B = jb.B;
    const int k = cfg_.k;
    for (auto& o : opt_)
        o->zero_grad();

    torch::Tensor q_taken, next_value, next_action;
    if (cfg_.arm == Arm::Independent) {
        std::vector<torch::Tensor> qt, nv, na;
        for (int i = 0; i < k; i++) {
            const ObsBatch o = select_slot(jb.obs, k, i);
            const ObsBatch n = select_slot(jb.next_obs, k, i);
            const auto a = k == 1 ? jb.actions : jb.actions.narrow(1, i, 1).contiguous();
            GhostTerms g = ghost_terms(online_[static_cast<size_t>(i)],
                                       target_[static_cast<size_t>(i)], o, n, a, B, 1,
                                       cfg_.combine_max, cfg_.adv_scale);
            qt.push_back(g.q_taken);
            nv.push_back(g.next_value);
            na.push_back(g.next_action);
        }
        if (k == 1) {
            q_taken = qt[0];
            next_value = nv[0];
            next_action = na[0];
        } else {
            q_taken = torch::cat(qt, 1);
            next_value = torch::cat(nv, 1);
            next_action = torch::cat(na, 1);
        }
    } else {
        GhostTerms g = ghost_terms(online_[0], target_[0], jb.obs, jb.next_obs, jb.actions, B, k,
                                   cfg_.combine_max, cfg_.adv_scale, !override_y);
        q_taken = g.q_taken;
        next_value = g.next_value;
        next_action = g.next_action;
    }

    namespace F = torch::nn::functional;
    const auto huber = F::HuberLossFuncOptions().reduction(torch::kNone).delta(1.0);
    torch::Tensor fitted, target, loss;
    {
        torch::Tensor y;
        torch::NoGradGuard ng;
        if (override_y) {
            y = jb.override_target; // the target is given (trainer key target=oracle)
        } else if (jb.nstep == 1) {
            // One-step targets (kept verbatim so n = 1 is bit-identical to the one-step learner).
            if (cfg_.arm == Arm::VDN) {
                const auto next_tot = next_value.sum(1);
                y = jb.reward +
                    cfg_.gamma * torch::where(jb.done, torch::zeros_like(next_tot), next_tot);
            } else {
                y = jb.reward.unsqueeze(1) +
                    cfg_.gamma * torch::where(jb.done.unsqueeze(1), torch::zeros_like(next_value),
                                              next_value);
            }
        } else {
            // n-step targets: per-row bootstrap factor gamma^m (m <= n, cut at the episode end).
            if (cfg_.arm == Arm::VDN) {
                const auto next_tot = next_value.sum(1);
                y = jb.reward +
                    jb.discount * torch::where(jb.done, torch::zeros_like(next_tot), next_tot);
            } else {
                y = jb.reward.unsqueeze(1) +
                    jb.discount.unsqueeze(1) * torch::where(jb.done.unsqueeze(1),
                                                            torch::zeros_like(next_value),
                                                            next_value);
            }
        }
        target = y;
    }
    if (cfg_.arm == Arm::VDN) {
        fitted = q_taken.sum(1);
        loss = F::huber_loss(fitted, target, huber).mean();
    } else {
        fitted = q_taken;
        loss = F::huber_loss(fitted, target, huber).mean(1).mean();
    }
    loss.backward();

    UpdateStats st;
    if (dbg) {
        dbg->grads.assign(online_.size(), {});
        dbg->clipped_grads.assign(online_.size(), {});
        dbg->grad_norm.assign(online_.size(), 0.0);
    }
    for (size_t n = 0; n < online_.size(); n++) {
        auto params = online_[n]->parameters();
        if (dbg)
            for (const auto& p : params)
                dbg->grads[n].push_back(p.grad().defined() ? p.grad().detach().clone()
                                                           : torch::zeros_like(p));
        const double norm = torch::nn::utils::clip_grad_norm_(params, cfg_.grad_clip);
        st.grad_norm_max = std::max(st.grad_norm_max, norm);
        if (dbg) {
            dbg->grad_norm[n] = norm;
            for (const auto& p : params)
                dbg->clipped_grads[n].push_back(p.grad().defined() ? p.grad().detach().clone()
                                                                   : torch::zeros_like(p));
        }
    }
    for (auto& o : opt_)
        o->step();
    updates_++;

    const auto f = fitted.detach();
    st.loss = loss.item<double>();
    st.fitted_min = f.min().item<double>();
    st.fitted_max = f.max().item<double>();
    st.fitted_mean = f.mean().item<double>();
    st.fitted_count = f.numel();
    {
        const auto td = target - f;
        st.td_mean = td.mean().item<double>();
        st.td_abs_mean = td.abs().mean().item<double>();
    }
    if (dbg) {
        dbg->q_taken = q_taken.detach().clone();
        if (next_action.defined()) dbg->next_action = next_action.clone();
        if (next_value.defined()) dbg->next_value = next_value.clone();
        dbg->fitted = f.clone();
        dbg->target = target.clone();
        dbg->loss = loss.detach().clone();
    }
    return st;
}

void Learner::sync_target() {
    for (size_t i = 0; i < online_.size(); i++)
        copy_parameters(*online_[i], *target_[i]);
}

std::string Learner::shape_string() const {
    return net_shape_of(cfg_.obs_dist_plane, cfg_.net_width, cfg_.net_fc, cfg_.combine_max);
}

void Learner::save_snapshot(const std::string& path, SnapshotMeta meta) const {
    meta.format = "pm-snapshot-v1";
    meta.obs_spec = obs_spec_version(cfg_.obs_dist_plane, cfg_.obs_egocentric);
    meta.net_shape = shape_string();
    meta.arm = arm_name(cfg_.arm);
    meta.k = cfg_.k;
    meta.num_networks = num_networks();
    meta.net_width = cfg_.net_width;
    meta.net_fc = cfg_.net_fc;
    meta.combine = cfg_.combine_max ? "max" : "mean";
    meta.adv_scale = cfg_.combine_max ? cfg_.adv_scale : 1.0;
#ifdef TORCH_VERSION
    meta.torch_version = TORCH_VERSION;
#else
    meta.torch_version = "unknown";
#endif
    write_snapshot(path, meta, online_);
}

LearnerConfig Learner::config_from_snapshot(const std::string& path, int H, int threads) {
    const SnapshotMeta meta = read_snapshot_meta(path);
    LearnerConfig c;
    c.arm = parse_arm(meta.arm);
    c.k = static_cast<int>(meta.k);
    c.H = H;
    c.threads = threads;
    c.obs_dist_plane = snapshot_obs_dist_plane(meta);
    c.obs_egocentric = snapshot_obs_egocentric(meta);
    c.net_width = static_cast<int>(meta.net_width);
    c.net_fc = static_cast<int>(meta.net_fc);
    c.combine_max = meta.combine == "max";
    c.adv_scale = meta.adv_scale;
    return c;
}

SnapshotMeta Learner::load_snapshot(const std::string& path) {
    torch::serialize::InputArchive ar;
    ar.load_from(path);
    const SnapshotMeta meta = read_meta(ar);
    auto mismatch = [&](const std::string& what, const std::string& got, const std::string& want) {
        throw std::runtime_error("snapshot " + path + ": " + what + " mismatch (file '" + got +
                                 "', expected '" + want + "')");
    };
    const std::string want_obs = obs_spec_version(cfg_.obs_dist_plane, cfg_.obs_egocentric);
    const std::string want_net = shape_string();
    if (meta.obs_spec != want_obs) mismatch("observation spec", meta.obs_spec, want_obs);
    if (meta.net_shape != want_net) mismatch("network shape", meta.net_shape, want_net);
    if (meta.arm != arm_name(cfg_.arm)) mismatch("arm", meta.arm, arm_name(cfg_.arm));
    if (meta.k != cfg_.k) mismatch("k", std::to_string(meta.k), std::to_string(cfg_.k));
    if (meta.num_networks != num_networks())
        mismatch("network count", std::to_string(meta.num_networks),
                 std::to_string(num_networks()));
    if (meta.net_width != cfg_.net_width || meta.net_fc != cfg_.net_fc ||
        (meta.combine == "max") != cfg_.combine_max)
        mismatch("network variant", meta.net_shape, want_net);
    if (cfg_.combine_max && !(meta.adv_scale > 0.0 && std::isfinite(meta.adv_scale)))
        throw std::runtime_error("snapshot " + path + ": bad adv_scale");
    // Load into fresh modules first so a failure leaves the learner unchanged.
    std::vector<DuelingNet> loaded;
    for (int i = 0; i < num_networks(); i++) {
        torch::serialize::InputArchive sub;
        if (!ar.try_read("net" + std::to_string(i), sub))
            throw std::runtime_error("snapshot " + path + ": missing net" + std::to_string(i));
        DuelingNet n(obs_planes(), cfg_.net_width, cfg_.net_fc);
        n->load(sub);
        if (count_parameters(*n) != parameters_per_network())
            throw std::runtime_error("snapshot " + path + ": parameter count mismatch");
        loaded.push_back(n);
    }
    for (int i = 0; i < num_networks(); i++) {
        copy_parameters(*loaded[static_cast<size_t>(i)], *online_[static_cast<size_t>(i)]);
        copy_parameters(*loaded[static_cast<size_t>(i)], *target_[static_cast<size_t>(i)]);
    }
    if (cfg_.combine_max) cfg_.adv_scale = meta.adv_scale;
    return meta;
}

namespace {

// The layout of a pm-imit-x-v1 network with arch "base" and the per-ghost head (ImitNetX in
// oracle_imit.hpp registers the same names in the same order).
struct ImitXBase : torch::nn::Module {
    ImitXBase(int in_planes, int width, int fc_w) {
        using namespace torch::nn;
        conv1 = register_module(
            "conv1", Conv2d(Conv2dOptions(in_planes, 16 * width, 3).stride(2).padding(1)));
        conv2 = register_module(
            "conv2", Conv2d(Conv2dOptions(16 * width, 32 * width, 3).stride(2).padding(1)));
        fc = register_module("fc", Linear(32 * width * 5 * 8 + kObsCtx, fc_w));
        head = register_module("head", Linear(fc_w, kNumGhostActions));
    }
    torch::nn::Conv2d conv1{nullptr}, conv2{nullptr};
    torch::nn::Linear fc{nullptr}, head{nullptr};
};

void copy_tensor(const torch::Tensor& src, torch::Tensor dst, const std::string& what) {
    if (!src.sizes().equals(dst.sizes()))
        throw std::runtime_error("init_from: size mismatch at " + what);
    dst.copy_(src);
}

} // namespace

std::string Learner::init_from(const std::string& path) {
    if (num_networks() != 1)
        throw std::runtime_error("init_from: needs one network (arm shared or vdn)");
    std::string format;
    {
        torch::serialize::InputArchive ar;
        ar.load_from(path);
        format = ivalue_string(ar, "format");
        if (format == "pm-imit-x-v1") {
            const std::string obs = ivalue_string(ar, "obs_spec");
            const std::string want_obs =
                obs_spec_version(cfg_.obs_dist_plane, cfg_.obs_egocentric);
            if (obs != want_obs)
                throw std::runtime_error("init_from " + path + ": observation '" + obs +
                                         "', the learner uses '" + want_obs + "'");
            if (ivalue_string(ar, "head") != "shared" || ivalue_string(ar, "arch") != "base")
                throw std::runtime_error("init_from " + path +
                                         ": needs the per-ghost head and arch base");
            const int64_t w = ivalue_int(ar, "width"), f = ivalue_int(ar, "fc");
            if (w != cfg_.net_width || f != cfg_.net_fc)
                throw std::runtime_error("init_from " + path + ": network width=" +
                                         std::to_string(w) + " fc=" + std::to_string(f) +
                                         ", the learner has net_width=" +
                                         std::to_string(cfg_.net_width) +
                                         " net_fc=" + std::to_string(cfg_.net_fc));
            torch::serialize::InputArchive sub;
            if (!ar.try_read("net0", sub))
                throw std::runtime_error("init_from " + path + ": missing net0");
            ImitXBase x(obs_planes(), cfg_.net_width, cfg_.net_fc);
            x.load(sub);
            DuelingNet probe(obs_planes(), cfg_.net_width, cfg_.net_fc);
            torch::NoGradGuard ng;
            // Into a fresh module first, so a size mismatch leaves the learner unchanged.
            copy_tensor(x.conv1->weight, probe->conv1->weight, "conv1.weight");
            copy_tensor(x.conv1->bias, probe->conv1->bias, "conv1.bias");
            copy_tensor(x.conv2->weight, probe->conv2->weight, "conv2.weight");
            copy_tensor(x.conv2->bias, probe->conv2->bias, "conv2.bias");
            copy_tensor(x.fc->weight, probe->fc->weight, "fc.weight");
            copy_tensor(x.fc->bias, probe->fc->bias, "fc.bias");
            copy_tensor(x.head->weight, probe->advantage->weight, "head.weight");
            copy_tensor(x.head->bias, probe->advantage->bias, "head.bias");
            probe->value->weight.zero_();
            probe->value->bias.zero_();
            copy_parameters(*probe, *online_[0]);
            copy_parameters(*probe, *target_[0]);
            return "pm-imit-x-v1 " + path + ": conv1, conv2, fc copied; action logits -> "
                   "advantage head; value head = 0";
        }
    }
    if (format != "pm-snapshot-v1")
        throw std::runtime_error("init_from " + path + ": unknown format '" + format + "'");
    load_snapshot(path);
    return "pm-snapshot-v1 " + path + ": all parameters copied";
}

void Learner::set_value_head(const std::vector<float>& weight, float bias, double adv_scale) {
    if (num_networks() != 1) throw std::runtime_error("set_value_head: needs one network");
    if (static_cast<int>(weight.size()) != cfg_.net_fc)
        throw std::invalid_argument("set_value_head: weight size must be net_fc");
    if (!(adv_scale > 0.0) || !std::isfinite(adv_scale))
        throw std::invalid_argument("set_value_head: adv_scale must be finite and > 0");
    torch::NoGradGuard ng;
    const auto w = torch::tensor(weight).view({1, cfg_.net_fc});
    for (DuelingNet* n : {&online_[0], &target_[0]}) {
        (*n)->value->weight.copy_(w);
        (*n)->value->bias.fill_(bias);
    }
    cfg_.adv_scale = adv_scale;
}

void Learner::save_state(torch::serialize::OutputArchive& ar) const {
    ar.write("learner_networks", c10::IValue(static_cast<int64_t>(online_.size())));
    ar.write("learner_updates", c10::IValue(updates_));
    ar.write("learner_adv_scale", c10::IValue(cfg_.adv_scale));
    ar.write("learner_shape", c10::IValue(shape_string()));
    for (size_t i = 0; i < online_.size(); i++) {
        torch::serialize::OutputArchive on, tg, op;
        online_[i]->save(on);
        target_[i]->save(tg);
        opt_[i]->save(op);
        ar.write("online" + std::to_string(i), on);
        ar.write("target" + std::to_string(i), tg);
        ar.write("adam" + std::to_string(i), op);
    }
}

void Learner::load_state(torch::serialize::InputArchive& ar) {
    if (ivalue_int(ar, "learner_networks") != static_cast<int64_t>(online_.size()) ||
        ivalue_string(ar, "learner_shape") != shape_string())
        throw std::runtime_error("checkpoint: the learner state does not fit this learner");
    std::vector<DuelingNet> on_l, tg_l;
    for (size_t i = 0; i < online_.size(); i++) {
        torch::serialize::InputArchive on, tg;
        if (!ar.try_read("online" + std::to_string(i), on) ||
            !ar.try_read("target" + std::to_string(i), tg))
            throw std::runtime_error("checkpoint: missing network " + std::to_string(i));
        DuelingNet a(obs_planes(), cfg_.net_width, cfg_.net_fc);
        DuelingNet b(obs_planes(), cfg_.net_width, cfg_.net_fc);
        a->load(on);
        b->load(tg);
        if (count_parameters(*a) != parameters_per_network() ||
            count_parameters(*b) != parameters_per_network())
            throw std::runtime_error("checkpoint: parameter count mismatch");
        on_l.push_back(a);
        tg_l.push_back(b);
    }
    for (size_t i = 0; i < online_.size(); i++) {
        copy_parameters(*on_l[i], *online_[i]);
        copy_parameters(*tg_l[i], *target_[i]);
        torch::serialize::InputArchive op;
        if (!ar.try_read("adam" + std::to_string(i), op))
            throw std::runtime_error("checkpoint: missing optimizer state");
        opt_[i]->load(op);
    }
    updates_ = ivalue_int(ar, "learner_updates");
    cfg_.adv_scale = ivalue_double(ar, "learner_adv_scale");
}

} // namespace pm
