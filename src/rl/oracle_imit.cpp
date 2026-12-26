#include "oracle_imit.hpp"

#include "provenance.hpp"

#include <torch/version.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <numbers>
#include <sstream>
#include <stdexcept>

#include <fcntl.h>
#include <unistd.h>

namespace pm {

// ---------------------------------------------------------------------------------------------
// Names

const char* imit_head_name(ImitHead h) {
    switch (h) {
    case ImitHead::Shared:
        return "shared";
    case ImitHead::Independent:
        return "independent";
    case ImitHead::Joint:
        return "joint";
    }
    return "?";
}

ImitHead parse_imit_head(const std::string& s) {
    if (s == "shared" || s == "decentralized") return ImitHead::Shared;
    if (s == "independent") return ImitHead::Independent;
    if (s == "joint") return ImitHead::Joint;
    throw std::invalid_argument("unknown head '" + s + "' (shared|independent|joint)");
}

void parse_imit_obs(const std::string& s, bool* dist_plane, bool* egocentric) {
    if (s == "plain") {
        *dist_plane = false;
        *egocentric = false;
    } else if (s == "ego") {
        *dist_plane = false;
        *egocentric = true;
    } else if (s == "ego+dist" || s == "dist+ego") {
        *dist_plane = true;
        *egocentric = true;
    } else if (s == "dist") {
        *dist_plane = true;
        *egocentric = false;
    } else {
        throw std::invalid_argument("unknown obs '" + s + "' (plain|ego|ego+dist|dist)");
    }
}

std::string imit_obs_name(bool dist_plane, bool egocentric) {
    return egocentric ? (dist_plane ? "ego+dist" : "ego") : (dist_plane ? "dist" : "plain");
}

const char* joint_net_shape(bool dist_plane) {
    return dist_plane
               ? "cnnlite-joint-v1 in=2x(7x20x29+6) conv3x3(7>16,s2,p1) conv3x3(16>32,s2,p1) "
                 "fc(1286>64) concat(2x64) head(128>16) joint=a0+4a1"
               : "cnnlite-joint-v1 in=2x(6x20x29+6) conv3x3(6>16,s2,p1) conv3x3(16>32,s2,p1) "
                 "fc(1286>64) concat(2x64) head(128>16) joint=a0+4a1";
}

// ---------------------------------------------------------------------------------------------
// JointNet

JointNetImpl::JointNetImpl(int in_planes) {
    using namespace torch::nn;
    if (in_planes != kObsPlanes && in_planes != kObsPlanesDist)
        throw std::invalid_argument("JointNet: in_planes must be 6 or 7");
    conv1 = register_module("conv1", Conv2d(Conv2dOptions(in_planes, 16, 3).stride(2).padding(1)));
    conv2 = register_module("conv2", Conv2d(Conv2dOptions(16, 32, 3).stride(2).padding(1)));
    fc = register_module("fc", Linear(32 * 5 * 8 + kObsCtx, 64));
    head = register_module("head", Linear(128, 16));
}

torch::Tensor JointNetImpl::features(const torch::Tensor& planes, const torch::Tensor& ctx) {
    auto h = torch::relu(conv1->forward(planes));
    h = torch::relu(conv2->forward(h));
    h = torch::cat({h.flatten(1), ctx}, 1);
    return torch::relu(fc->forward(h));
}

torch::Tensor JointNetImpl::forward(const torch::Tensor& planes, const torch::Tensor& ctx) {
    const auto f = features(planes, ctx);
    return head->forward(f.view({f.size(0) / 2, 128}));
}

// ---------------------------------------------------------------------------------------------
// ImitNetX (opt-in diagnostic network)

std::string imit_x_shape(bool joint, int in_planes, const std::string& arch, int width, int fc) {
    return std::string("imitx-v1 head=") + (joint ? "joint" : "shared") +
           " in=" + std::to_string(in_planes) + " arch=" + arch + " width=" +
           std::to_string(width) + " fc=" + std::to_string(fc);
}

ImitNetXImpl::ImitNetXImpl(int in_planes, const std::string& arch, int width, int fc_w, bool jnt)
    : joint(jnt), fc_width(fc_w) {
    using namespace torch::nn;
    if (in_planes != kObsPlanes && in_planes != kObsPlanesDist)
        throw std::invalid_argument("ImitNetX: in_planes must be 6 or 7");
    if (width < 1 || width > 16 || fc_w < 8 || fc_w > 4096)
        throw std::invalid_argument("ImitNetX: width must be 1..16 and fc 8..4096");
    const int c1 = 16 * width, c2 = 32 * width;
    int flat = 0;
    auto add = [&](int in, int out, int stride) {
        convs.push_back(
            register_module("conv" + std::to_string(convs.size() + 1),
                            Conv2d(Conv2dOptions(in, out, 3).stride(stride).padding(1))));
    };
    if (arch == "base") {
        add(in_planes, c1, 2);
        add(c1, c2, 2);
        flat = c2 * 5 * 8;
    } else if (arch == "s1") {
        add(in_planes, c1, 1);
        add(c1, c2, 2);
        flat = c2 * 10 * 15;
    } else if (arch == "deep") {
        add(in_planes, c1, 1);
        add(c1, c2, 2);
        add(c2, c2, 2);
        flat = c2 * 5 * 8;
    } else {
        throw std::invalid_argument("unknown arch '" + arch + "' (base|s1|deep)");
    }
    fc = register_module("fc", Linear(flat + kObsCtx, fc_w));
    head = register_module("head", joint ? Linear(2 * fc_w, 16) : Linear(fc_w, 4));
}

torch::Tensor ImitNetXImpl::features(const torch::Tensor& planes, const torch::Tensor& ctx) {
    torch::Tensor h = planes;
    for (auto& c : convs)
        h = torch::relu(c->forward(h));
    h = torch::cat({h.flatten(1), ctx}, 1);
    return torch::relu(fc->forward(h));
}

torch::Tensor ImitNetXImpl::forward(const torch::Tensor& planes, const torch::Tensor& ctx) {
    const auto f = features(planes, ctx);
    if (!joint) return head->forward(f);
    return head->forward(f.view({f.size(0) / 2, 2 * fc_width}));
}

// ---------------------------------------------------------------------------------------------
// Encoding

ObsBatch encode_items(const ImitItem* items, int64_t count, int H, bool dist_plane,
                      bool egocentric, int threads) {
    const int psize = obs_plane_size(dist_plane);
    ObsBatch b;
    b.planes = torch::empty({count * 2, obs_planes(dist_plane), kObsRows, kObsCols}, torch::kFloat32);
    b.ctx = torch::empty({count * 2, kObsCtx}, torch::kFloat32);
    b.legal = torch::empty({count * 2, kNumGhostActions}, torch::kBool);
    float* pp = b.planes.data_ptr<float>();
    float* pc = b.ctx.data_ptr<float>();
    bool* pl = b.legal.data_ptr<bool>();
    const int nt = std::max(1, threads);
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1 && count >= 64)
    for (int64_t i = 0; i < count; i++) {
        const ImitItem& it = items[i];
        for (int slot = 0; slot < 2; slot++) {
            const int64_t row = i * 2 + slot;
            encode(*it.m, it.s, slot, H, pp + row * psize, pc + row * kObsCtx, dist_plane,
                   egocentric);
            legal_mask(*it.m, it.s, slot, pl + row * kNumGhostActions);
        }
    }
    return b;
}

// ---------------------------------------------------------------------------------------------
// ImitModel

namespace {

constexpr float kMasked = -1e9f;

uint64_t joint_init_seed(uint64_t seed) {
    Stream st(stream_key("imit-joint-init", seed, 0));
    return st.next_u64() >> 32;
}

uint64_t x_init_seed(uint64_t seed) {
    Stream st(stream_key("imit-x-init", seed, 0));
    return st.next_u64() >> 32;
}

std::string archive_string(torch::serialize::InputArchive& ar, const char* key) {
    c10::IValue v;
    if (!ar.try_read(key, v) || !v.isString())
        throw std::runtime_error(std::string("snapshot: missing field ") + key);
    return v.toStringRef();
}

void check_extra_H(const std::string& path, const std::string& extra, int H) {
    std::istringstream ex(extra);
    std::string line;
    while (std::getline(ex, line))
        if (line.rfind("H=", 0) == 0 && std::stoi(line.substr(2)) != H)
            throw std::runtime_error("snapshot " + path + " was trained with " + line +
                                     ", evaluation uses H=" + std::to_string(H));
}

struct Raw {
    torch::Tensor dec;   // [B, 2, 4] masked per-ghost outputs (decentralized heads)
    torch::Tensor joint; // [B, 16] masked joint logits (joint head)
};

} // namespace

ImitModel::ImitModel(const ImitModelConfig& cfg) : cfg_(cfg) {
    if (cfg.threads > 0) torch::set_num_threads(cfg.threads);
    if (cfg.extended()) {
        if (cfg.head == ImitHead::Independent)
            throw std::invalid_argument("ImitModel: arch/width/fc need head shared or joint");
        torch::manual_seed(x_init_seed(cfg.seed));
        xnet_ = ImitNetX(obs_planes(cfg.obs_dist_plane), cfg.arch, cfg.width, cfg.fc,
                         cfg.head == ImitHead::Joint);
        return;
    }
    if (cfg.head == ImitHead::Joint) {
        torch::manual_seed(joint_init_seed(cfg.seed));
        joint_ = JointNet(obs_planes(cfg.obs_dist_plane));
    } else {
        LearnerConfig lc;
        lc.arm = cfg.head == ImitHead::Shared ? Arm::Shared : Arm::Independent;
        lc.k = 2;
        lc.H = cfg.H;
        lc.seed = cfg.seed;
        lc.threads = cfg.threads;
        lc.obs_dist_plane = cfg.obs_dist_plane;
        lc.obs_egocentric = cfg.obs_egocentric;
        learner_ = std::make_unique<Learner>(lc);
    }
}

namespace {

Raw raw_outputs(const ImitModelConfig& cfg, Learner* learner, JointNet& joint, ImitNetX& xnet,
                const ObsBatch& ob, int64_t B) {
    Raw r;
    if (!xnet.is_empty()) {
        const auto l = ob.legal.view({B, 2, 4});
        const auto out = xnet->forward(ob.planes, ob.ctx);
        if (cfg.head == ImitHead::Joint) {
            const auto lj = (l.select(1, 1).unsqueeze(2).logical_and(l.select(1, 0).unsqueeze(1)))
                                .reshape({B, 16});
            r.joint = out.masked_fill(lj.logical_not(), kMasked);
        } else {
            r.dec = out.view({B, 2, 4}).masked_fill(l.logical_not(), kMasked);
        }
        return r;
    }
    if (!learner) {
        const auto l = ob.legal.view({B, 2, 4});
        const auto lj =
            (l.select(1, 1).unsqueeze(2).logical_and(l.select(1, 0).unsqueeze(1))).reshape({B, 16});
        r.joint = joint->forward(ob.planes, ob.ctx).masked_fill(lj.logical_not(), kMasked);
        return r;
    }
    torch::Tensor q;
    // policy_scores: the Q-values, or the raw advantages for a max-combine network (the values
    // its greedy choice is made on; Learner). The registered networks are unchanged.
    if (learner->num_networks() == 1) {
        q = learner->policy_scores(0, ob).view({B, 2, 4});
    } else {
        std::vector<torch::Tensor> qs;
        for (int i = 0; i < 2; i++) {
            const ObsBatch sel = select_slot(ob, 2, i);
            qs.push_back(learner->policy_scores(i, sel));
        }
        q = torch::stack(qs, 1);
    }
    r.dec = q.masked_fill(ob.legal.view({B, 2, 4}).logical_not(), kMasked);
    return r;
}

torch::Tensor logp_of(const Raw& r, int64_t B) {
    if (r.joint.defined()) return torch::log_softmax(r.joint, 1);
    const auto lp = torch::log_softmax(r.dec, 2);
    // joint[b, a1 * 4 + a0] = lp1[b, a1] + lp0[b, a0]
    return (lp.select(1, 1).unsqueeze(2) + lp.select(1, 0).unsqueeze(1)).reshape({B, 16});
}

std::vector<int> greedy_of(const Raw& r, int64_t B) {
    std::vector<int> out(static_cast<size_t>(B));
    if (r.joint.defined()) {
        const auto t = r.joint.detach().contiguous();
        const float* x = t.data_ptr<float>();
        for (int64_t b = 0; b < B; b++) {
            int best = 0;
            for (int j = 1; j < 16; j++)
                if (x[b * 16 + j] > x[b * 16 + best]) best = j;
            out[static_cast<size_t>(b)] = best;
        }
        return out;
    }
    const auto t = r.dec.detach().contiguous();
    const float* x = t.data_ptr<float>();
    for (int64_t b = 0; b < B; b++) {
        int a[2];
        for (int i = 0; i < 2; i++) {
            const float* q = x + (b * 2 + i) * 4;
            int best = 0;
            for (int d = 1; d < 4; d++)
                if (q[d] > q[best]) best = d; // masked entries are -1e9: never chosen over a legal one
            a[i] = best;
        }
        out[static_cast<size_t>(b)] = a[0] + 4 * a[1];
    }
    return out;
}

} // namespace

torch::Tensor ImitModel::joint_logp(const ObsBatch& ob, int64_t B) {
    return logp_of(raw_outputs(cfg_, learner_.get(), joint_, xnet_, ob, B), B);
}

void ImitModel::evaluate(const ObsBatch& ob, int64_t B, torch::Tensor* logp,
                         std::vector<int>* greedy) {
    const Raw r = raw_outputs(cfg_, learner_.get(), joint_, xnet_, ob, B);
    if (logp) *logp = logp_of(r, B);
    if (greedy) *greedy = greedy_of(r, B);
}

std::vector<int> ImitModel::greedy(const ObsBatch& ob, int64_t B) {
    torch::NoGradGuard ng;
    return greedy_of(raw_outputs(cfg_, learner_.get(), joint_, xnet_, ob, B), B);
}

std::vector<torch::Tensor> ImitModel::parameters() const {
    if (!xnet_.is_empty()) return xnet_->parameters();
    if (!learner_) return joint_->parameters();
    std::vector<torch::Tensor> ps;
    for (int i = 0; i < learner_->num_networks(); i++)
        for (const auto& p : learner_->online(i)->parameters())
            ps.push_back(p);
    return ps;
}

int64_t ImitModel::num_parameters() const {
    int64_t s = 0;
    for (const auto& p : parameters())
        s += p.numel();
    return s;
}

void ImitModel::save(const std::string& path, const std::string& commit,
                     const std::string& extra) const {
    const std::string ex = "H=" + std::to_string(cfg_.H) + "\nimitation=oracle\nimit_head=" +
                           imit_head_name(cfg_.head) + "\n" + extra;
    if (!xnet_.is_empty()) {
        torch::serialize::OutputArchive ar;
        ar.write("format", c10::IValue(std::string(kImitXFormat)));
        ar.write("obs_spec", c10::IValue(std::string(
                                 obs_spec_version(cfg_.obs_dist_plane, cfg_.obs_egocentric))));
        ar.write("net_shape",
                 c10::IValue(imit_x_shape(cfg_.head == ImitHead::Joint,
                                          obs_planes(cfg_.obs_dist_plane), cfg_.arch, cfg_.width,
                                          cfg_.fc)));
        ar.write("head", c10::IValue(std::string(imit_head_name(cfg_.head))));
        ar.write("arch", c10::IValue(cfg_.arch));
        ar.write("width", c10::IValue(static_cast<int64_t>(cfg_.width)));
        ar.write("fc", c10::IValue(static_cast<int64_t>(cfg_.fc)));
        ar.write("k", c10::IValue(static_cast<int64_t>(2)));
        ar.write("commit", c10::IValue(commit));
        ar.write("extra", c10::IValue(ex));
        torch::serialize::OutputArchive sub;
        xnet_->save(sub);
        ar.write("net0", sub);
        ar.save_to(path);
        return;
    }
    if (learner_) {
        learner_->sync_target();
        SnapshotMeta meta;
        meta.commit = commit;
        meta.extra = ex;
        learner_->save_snapshot(path, meta);
        return;
    }
    torch::serialize::OutputArchive ar;
    ar.write("format", c10::IValue(std::string(kImitJointFormat)));
    ar.write("obs_spec",
             c10::IValue(std::string(obs_spec_version(cfg_.obs_dist_plane, cfg_.obs_egocentric))));
    ar.write("net_shape", c10::IValue(std::string(joint_net_shape(cfg_.obs_dist_plane))));
    ar.write("k", c10::IValue(static_cast<int64_t>(2)));
#ifdef TORCH_VERSION
    ar.write("torch_version", c10::IValue(std::string(TORCH_VERSION)));
#else
    ar.write("torch_version", c10::IValue(std::string("unknown")));
#endif
    ar.write("commit", c10::IValue(commit));
    ar.write("extra", c10::IValue(ex));
    torch::serialize::OutputArchive sub;
    joint_->save(sub);
    ar.write("net0", sub);
    ar.save_to(path);
}

std::unique_ptr<ImitModel> ImitModel::load(const std::string& path, int H, int threads) {
    std::string format;
    {
        torch::serialize::InputArchive ar;
        ar.load_from(path);
        format = archive_string(ar, "format");
        if (format == kImitXFormat) {
            SnapshotMeta meta;
            meta.obs_spec = archive_string(ar, "obs_spec");
            ImitModelConfig cfg;
            cfg.head = parse_imit_head(archive_string(ar, "head"));
            cfg.obs_dist_plane = snapshot_obs_dist_plane(meta);
            cfg.obs_egocentric = snapshot_obs_egocentric(meta);
            cfg.H = H;
            cfg.threads = threads;
            cfg.arch = archive_string(ar, "arch");
            c10::IValue w, f;
            if (!ar.try_read("width", w) || !ar.try_read("fc", f) || !w.isInt() || !f.isInt())
                throw std::runtime_error("snapshot " + path + ": missing width / fc");
            cfg.width = static_cast<int>(w.toInt());
            cfg.fc = static_cast<int>(f.toInt());
            if (!cfg.extended() ||
                archive_string(ar, "net_shape") !=
                    imit_x_shape(cfg.head == ImitHead::Joint, obs_planes(cfg.obs_dist_plane),
                                 cfg.arch, cfg.width, cfg.fc))
                throw std::runtime_error("snapshot " + path + ": network shape mismatch");
            check_extra_H(path, archive_string(ar, "extra"), H);
            auto mdl = std::make_unique<ImitModel>(cfg);
            torch::serialize::InputArchive sub;
            if (!ar.try_read("net0", sub))
                throw std::runtime_error("snapshot " + path + ": missing net0");
            mdl->xnet_->load(sub);
            return mdl;
        }
        if (format == kImitJointFormat) {
            SnapshotMeta meta;
            meta.obs_spec = archive_string(ar, "obs_spec");
            ImitModelConfig cfg;
            cfg.head = ImitHead::Joint;
            cfg.obs_dist_plane = snapshot_obs_dist_plane(meta);
            cfg.obs_egocentric = snapshot_obs_egocentric(meta);
            cfg.H = H;
            cfg.threads = threads;
            if (archive_string(ar, "net_shape") != joint_net_shape(cfg.obs_dist_plane))
                throw std::runtime_error("snapshot " + path + ": network shape mismatch");
            check_extra_H(path, archive_string(ar, "extra"), H);
            auto mdl = std::make_unique<ImitModel>(cfg);
            torch::serialize::InputArchive sub;
            if (!ar.try_read("net0", sub))
                throw std::runtime_error("snapshot " + path + ": missing net0");
            mdl->joint_->load(sub);
            return mdl;
        }
    }
    const SnapshotMeta meta = read_snapshot_meta(path); // throws on an unknown format
    if (meta.k != 2) throw std::runtime_error("snapshot " + path + ": k must be 2");
    check_extra_H(path, meta.extra, H);
    const Arm arm = parse_arm(meta.arm);
    ImitModelConfig cfg;
    cfg.head = arm == Arm::Independent ? ImitHead::Independent : ImitHead::Shared;
    cfg.obs_dist_plane = snapshot_obs_dist_plane(meta);
    cfg.obs_egocentric = snapshot_obs_egocentric(meta);
    cfg.H = H;
    cfg.threads = threads;
    auto mdl = std::make_unique<ImitModel>(cfg);
    const LearnerConfig snap = Learner::config_from_snapshot(path, H, threads);
    if (arm == Arm::VDN || snap.variant()) {
        // VDN: one shared network, acts exactly like the Shared layout. A network variant
        // (width, fc, max combine): the learner is rebuilt with the snapshot's own settings.
        LearnerConfig lc = mdl->learner_->config();
        lc.arm = arm;
        lc.net_width = snap.net_width;
        lc.net_fc = snap.net_fc;
        lc.combine_max = snap.combine_max;
        lc.adv_scale = snap.adv_scale;
        mdl->learner_ = std::make_unique<Learner>(lc);
    }
    mdl->learner_->load_snapshot(path);
    return mdl;
}

// ---------------------------------------------------------------------------------------------
// Evaluator adapter

ImitEvalPolicy::ImitEvalPolicy(std::unique_ptr<ImitModel> model, std::string name,
                               std::string checkpoint)
    : model_(std::move(model)), name_(std::move(name)), checkpoint_(std::move(checkpoint)) {}

void ImitEvalPolicy::act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
                         std::vector<float>* q) {
    if (s.k != 2) throw std::invalid_argument("ImitEvalPolicy: k must be 2");
    if (q) q->clear();
    bool explore[2] = {false, false};
    for (int i = 0; i < 2; i++) {
        if (stream.uniform01() < eps) {
            const uint8_t legal = ghost_legal(m, s.ghost[i]);
            int dirs[4], n = 0;
            for (int a = 0; a < 4; a++)
                if ((legal >> a) & 1) dirs[n++] = a;
            out[i] = dirs[stream.uniform(static_cast<uint64_t>(n))];
            explore[i] = true;
        }
    }
    if (explore[0] && explore[1]) return;
    const ImitModelConfig& c = model_->config();
    const ImitItem it{&m, s};
    const ObsBatch ob = encode_items(&it, 1, c.H, c.obs_dist_plane, c.obs_egocentric, 1);
    const int j = model_->greedy(ob, 1)[0];
    if (!explore[0]) out[0] = j & 3;
    if (!explore[1]) out[1] = j >> 2;
}

std::unique_ptr<EvalPolicy> make_imit_eval_policy(const std::string& spec, int H, int threads) {
    if (spec.rfind("imit:", 0) == 0) {
        const std::string path = spec.substr(5);
        auto mdl = ImitModel::load(path, H, threads);
        const std::string name = std::string("imit:") + imit_head_name(mdl->config().head) + ":" +
                                 imit_obs_name(mdl->config().obs_dist_plane,
                                               mdl->config().obs_egocentric);
        return std::make_unique<ImitEvalPolicy>(std::move(mdl), name,
                                                std::filesystem::path(path).filename().string());
    }
    return make_eval_policy(spec, 2, H, threads);
}

// ---------------------------------------------------------------------------------------------
// Data

std::vector<std::string> read_map_list(const std::string& list_file, const std::string& root) {
    const std::string path = resolve_path(list_file, root);
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::vector<std::string> out;
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream ls(line);
        std::string first;
        if (!(ls >> first) || first[0] == '#') continue;
        out.push_back(list_entry_path(first, path, root, true));
    }
    if (out.empty()) throw std::runtime_error(path + ": no maps");
    return out;
}

std::string imit_dataset_path(const std::string& data_dir, const std::string& map_name,
                              const std::string& labels) {
    return data_dir + "/" + map_name + "." + labels + ".imitds";
}

std::vector<ImitMapData> load_imit_maps(const std::string& list_file, const std::string& data_dir,
                                        const std::string& labels, int H, const std::string& root) {
    std::vector<ImitMapData> out;
    for (const std::string& mp : read_map_list(list_file, root)) {
        ImitMapData d{mp, Maze::load(mp), {}};
        const std::string dp = imit_dataset_path(data_dir, d.maze.name(), labels);
        d.data = OracleDataset::load(dp);
        if (d.data.map_sha256 != d.maze.file_sha256() || d.data.n != d.maze.n())
            throw std::runtime_error(dp + ": state set of another map");
        if (evader_set_name(d.data.labels) != labels)
            throw std::runtime_error(dp + ": labels differ from '" + labels + "'");
        if (d.data.H != H) throw std::runtime_error(dp + ": H differs");
        out.push_back(std::move(d));
    }
    return out;
}

void StateMetrics::add(const StateMetrics& o) {
    n += o.n;
    valid += o.valid;
    g0_valid += o.g0_valid;
    g1_valid += o.g1_valid;
    lost += o.lost;
    regret_sum += o.regret_sum;
    nll_sum += o.nll_sum;
}

namespace {

State state_of(const OracleSample& o, int t) {
    State s;
    s.k = 2;
    s.pac = o.p;
    s.ghost[0] = o.g0;
    s.ghost[1] = o.g1;
    s.t = t;
    return s;
}

torch::Tensor optimal_mask(const std::vector<const OracleSample*>& ss) {
    auto t = torch::empty({static_cast<int64_t>(ss.size()), 16}, torch::kBool);
    bool* p = t.data_ptr<bool>();
    for (size_t b = 0; b < ss.size(); b++)
        for (int j = 0; j < 16; j++)
            p[b * 16 + static_cast<size_t>(j)] = (ss[b]->optimal >> j) & 1;
    return t;
}

torch::Tensor set_nll(const torch::Tensor& logp, const torch::Tensor& optimal) {
    return -torch::logsumexp(logp.masked_fill(optimal.logical_not(), kMasked), 1);
}

void score(const OracleSample& o, int j, StateMetrics& m) {
    m.n++;
    const bool valid = (o.optimal >> j) & 1;
    m.valid += valid;
    const int a0 = j & 3, a1 = j >> 2;
    bool v0 = false, v1 = false;
    for (int x = 0; x < 4; x++) {
        v0 = v0 || ((o.optimal >> (a0 + 4 * x)) & 1);
        v1 = v1 || ((o.optimal >> (x + 4 * a1)) & 1);
    }
    m.g0_valid += v0;
    m.g1_valid += v1;
    const uint8_t r = o.regret[j];
    if (r == kRegretIllegal) throw std::logic_error("greedy joint action is illegal");
    if (r == kRegretInf) {
        m.lost++;
        m.regret_sum += kImitRegretCap;
    } else {
        m.regret_sum += std::min<int>(r, kImitRegretCap);
    }
}

} // namespace

std::vector<StateGroup> eval_states(ImitModel& model, const std::vector<ImitMapData>& maps,
                                    int64_t max_per_group, int heldout_only) {
    torch::NoGradGuard ng;
    const ImitModelConfig& c = model.config();
    std::vector<StateGroup> out;
    const size_t B = 1024;
    for (const ImitMapData& md : maps) {
        std::map<std::pair<int, int>, StateGroup> groups;
        std::map<std::pair<int, int>, int64_t> taken;
        std::vector<const OracleSample*> sel;
        for (const OracleSample& o : md.data.samples) {
            if (heldout_only >= 0 && o.heldout != heldout_only) continue;
            const auto key = std::make_pair(int(o.kind), int(o.heldout));
            if (max_per_group > 0 && taken[key] >= max_per_group) continue;
            taken[key]++;
            sel.push_back(&o);
        }
        std::vector<ImitItem> items;
        std::vector<const OracleSample*> part;
        for (size_t from = 0; from < sel.size(); from += B) {
            const size_t cnt = std::min(B, sel.size() - from);
            items.clear();
            part.assign(sel.begin() + static_cast<long>(from),
                        sel.begin() + static_cast<long>(from + cnt));
            for (const OracleSample* o : part)
                items.push_back(ImitItem{&md.maze, state_of(*o, o->t)});
            const ObsBatch ob = encode_items(items.data(), static_cast<int64_t>(cnt), c.H,
                                             c.obs_dist_plane, c.obs_egocentric, c.threads);
            torch::Tensor logp;
            std::vector<int> greedy;
            model.evaluate(ob, static_cast<int64_t>(cnt), &logp, &greedy);
            const auto nll = set_nll(logp, optimal_mask(part)).to(torch::kFloat64).contiguous();
            const double* pn = nll.data_ptr<double>();
            for (size_t b = 0; b < cnt; b++) {
                const OracleSample& o = *part[b];
                StateGroup& g = groups[{int(o.kind), int(o.heldout)}];
                score(o, greedy[b], g.m);
                g.m.nll_sum += pn[b];
            }
        }
        for (auto& [key, g] : groups) {
            g.map = md.maze.name();
            g.kind = key.first;
            g.heldout = key.second;
            out.push_back(g);
        }
    }
    return out;
}

const char* imit_subset_name(int heldout) {
    return heldout == 0 ? "trained" : heldout == kHeldout ? "heldout" : "heldout_seen";
}

StateMetrics pool(const std::vector<StateGroup>& g, int heldout, int kind) {
    StateMetrics m;
    for (const StateGroup& x : g)
        if ((heldout < 0 || x.heldout == heldout) && (kind < 0 || x.kind == kind)) m.add(x.m);
    return m;
}

// ---------------------------------------------------------------------------------------------
// Training

namespace {

std::string fmt(double v) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.6f", v);
    return buf;
}

} // namespace

ImitTrainConfig imit_train_config_from(const KeyValues& kv) {
    ImitTrainConfig c;
    for (const auto& [k, v] : kv) {
        if (k == "head") c.head = v;
        else if (k == "obs") c.obs = v;
        else if (k == "labels") c.labels = v;
        else if (k == "seed") c.seed = std::stoull(v);
        else if (k == "epochs") c.epochs = std::stoi(v);
        else if (k == "batch") c.batch = std::stoi(v);
        else if (k == "lr") c.lr = std::stod(v);
        else if (k == "lr_final") c.lr_final = std::stod(v);
        else if (k == "threads") c.threads = std::stoi(v);
        else if (k == "H") c.H = std::stoi(v);
        else if (k == "train_maps") c.train_maps = v;
        else if (k == "val_maps") c.val_maps = v;
        else if (k == "data_dir") c.data_dir = v;
        else if (k == "out_dir") c.out_dir = v;
        else if (k == "train_limit") c.train_limit = std::stoll(v);
        else if (k == "monitor_per_group") c.monitor_per_group = std::stoll(v);
        else if (k == "arch") c.arch = v;
        else if (k == "width") c.width = std::stoi(v);
        else if (k == "fc") c.fc = std::stoi(v);
        else if (k == "eval_every") c.eval_every = std::stoi(v);
        else if (k == "resume") c.resume = std::stoi(v) != 0;
        else if (k == "stop_after") c.stop_after = std::stoi(v);
        else throw std::invalid_argument("unknown key '" + k + "'");
    }
    parse_imit_head(c.head);
    bool d = false, e = false;
    parse_imit_obs(c.obs, &d, &e);
    parse_evader_set(c.labels);
    if (c.epochs < 0 || c.batch < 1 || !(c.lr > 0) || !(c.lr_final > 0) || c.H < 1 || c.H > 256)
        throw std::invalid_argument("imit config: bad value");
    if (c.arch != "base" && c.arch != "s1" && c.arch != "deep")
        throw std::invalid_argument("unknown arch '" + c.arch + "' (base|s1|deep)");
    if (c.width < 1 || c.width > 16 || c.fc < 8 || c.fc > 4096 || c.eval_every < 1)
        throw std::invalid_argument("imit config: bad width / fc / eval_every");
    if (c.data_dir.empty() || c.out_dir.empty())
        throw std::invalid_argument("imit config: data_dir and out_dir are required");
    return c;
}

std::string imit_train_config_text(const ImitTrainConfig& c) {
    std::ostringstream o;
    o << "head=" << c.head << "\nobs=" << c.obs << "\nlabels=" << c.labels << "\nseed=" << c.seed
      << "\nepochs=" << c.epochs << "\nbatch=" << c.batch << "\nlr=" << c.lr
      << "\nlr_final=" << c.lr_final << "\nthreads=" << c.threads << "\nH=" << c.H
      << "\ntrain_maps=" << c.train_maps << "\nval_maps=" << c.val_maps
      << "\ndata_dir=" << c.data_dir << "\nout_dir=" << c.out_dir
      << "\ntrain_limit=" << c.train_limit << "\nmonitor_per_group=" << c.monitor_per_group << "\n";
    // Opt-in keys: listed only when set, so the text of a default run is unchanged.
    if (c.arch != "base" || c.width != 1 || c.fc != 64)
        o << "arch=" << c.arch << "\nwidth=" << c.width << "\nfc=" << c.fc << "\n";
    if (c.eval_every != 1) o << "eval_every=" << c.eval_every << "\n";
    if (c.resume) o << "resume=1\n";
    return o.str();
}

void sync_path(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return;
    ::fsync(fd);
    ::close(fd);
}

void sync_rename(const std::string& tmp, const std::string& path) {
    sync_path(tmp);
    std::filesystem::rename(tmp, path);
    const std::string dir = std::filesystem::path(path).parent_path().string();
    sync_path(dir.empty() ? "." : dir);
}

std::string imit_prev_checkpoint(const std::string& path) {
    const std::filesystem::path p(path);
    return (p.parent_path() / (p.stem().string() + ".prev" + p.extension().string())).string();
}

void save_imit_checkpoint(const std::string& path, const ImitModel& model,
                          torch::optim::Adam& opt, const std::string& meta) {
    torch::serialize::OutputArchive ar;
    ar.write("format", c10::IValue(std::string("pm-imit-ckpt-v1")));
    ar.write("meta", c10::IValue(meta));
    const std::vector<torch::Tensor> ps = model.parameters();
    ar.write("n_params", c10::IValue(static_cast<int64_t>(ps.size())));
    for (size_t i = 0; i < ps.size(); i++)
        ar.write("p" + std::to_string(i), ps[i]);
    torch::serialize::OutputArchive sub;
    opt.save(sub);
    ar.write("adam", sub);
    ar.save_to(path + ".tmp");
    sync_path(path + ".tmp");
    // Keep the checkpoint before this one under a second name. `path` itself is never absent.
    if (std::filesystem::exists(path)) {
        const std::string prev = imit_prev_checkpoint(path);
        std::error_code ec;
        std::filesystem::remove(prev, ec);
        std::filesystem::create_hard_link(path, prev, ec);
    }
    sync_rename(path + ".tmp", path);
}

namespace {
void load_checkpoint_file(const std::string& path, ImitModel& model, torch::optim::Adam& opt,
                          std::string* meta) {
    torch::serialize::InputArchive ar;
    ar.load_from(path);
    if (archive_string(ar, "format") != "pm-imit-ckpt-v1")
        throw std::runtime_error("checkpoint " + path + ": unknown format");
    if (meta) *meta = archive_string(ar, "meta");
    const std::vector<torch::Tensor> ps = model.parameters();
    c10::IValue n;
    if (!ar.try_read("n_params", n) || !n.isInt() || n.toInt() != static_cast<int64_t>(ps.size()))
        throw std::runtime_error("checkpoint " + path + ": does not fit the model");
    torch::NoGradGuard ng;
    for (size_t i = 0; i < ps.size(); i++) {
        torch::Tensor t;
        ar.read("p" + std::to_string(i), t);
        if (t.sizes() != ps[i].sizes())
            throw std::runtime_error("checkpoint " + path + ": does not fit the model");
        torch::Tensor dst = ps[i];
        dst.copy_(t);
    }
    torch::serialize::InputArchive sub;
    if (!ar.try_read("adam", sub))
        throw std::runtime_error("checkpoint " + path + ": missing optimizer state");
    opt.load(sub);
}
} // namespace

bool load_imit_checkpoint(const std::string& path, ImitModel& model, torch::optim::Adam& opt,
                          std::string* meta, bool* fell_back) {
    if (fell_back) *fell_back = false;
    if (!std::filesystem::exists(path)) return false;
    try {
        load_checkpoint_file(path, model, opt, meta);
    } catch (const std::exception& e) {
        const std::string prev = imit_prev_checkpoint(path);
        if (!fell_back || !std::filesystem::exists(prev)) throw;
        std::fprintf(stderr, "checkpoint %s cannot be read; using %s\n", path.c_str(),
                     prev.c_str());
        load_checkpoint_file(prev, model, opt, meta);
        *fell_back = true;
    }
    return true;
}

int imit_record_resume(const std::string& out_dir, const std::string& note, bool fell_back) {
    const std::string path = out_dir + "/resumes.log";
    {
        std::ofstream f(path, std::ios::app);
        f << static_cast<long long>(std::time(nullptr)) << ' ' << note
          << (fell_back ? " [fallback to the previous checkpoint]" : "") << "\n";
        if (!f) throw std::runtime_error("cannot write " + path);
    }
    sync_path(path);
    std::ifstream in(path);
    std::string line;
    int n = 0;
    while (std::getline(in, line))
        n++;
    return n;
}

void imit_clear_resumes(const std::string& out_dir) {
    std::error_code ec;
    std::filesystem::remove(out_dir + "/resumes.log", ec);
}

int imit_count_fallbacks(const std::string& out_dir) {
    std::ifstream in(out_dir + "/resumes.log");
    std::string line;
    int n = 0;
    while (std::getline(in, line))
        n += line.find("[fallback") != std::string::npos;
    return n;
}

void imit_warm_up(ImitModel& model, torch::optim::Adam& opt, const ObsBatch& ob,
                  const torch::Tensor& optimal) {
    opt.zero_grad();
    const auto loss = imit_set_nll(model.joint_logp(ob, optimal.size(0)), optimal).mean();
    loss.backward();
    opt.zero_grad();
}

std::string imit_meta_get(const std::string& meta, const std::string& key) {
    std::istringstream in(meta);
    std::string line;
    while (std::getline(in, line))
        if (line.size() > key.size() && line[key.size()] == '=' && line.rfind(key, 0) == 0)
            return line.substr(key.size() + 1);
    return "";
}

std::string imit_one_line(const std::string& text) {
    std::string out = text;
    std::replace(out.begin(), out.end(), '\n', ';');
    return out;
}

void truncate_text_file(const std::string& path, size_t lines) {
    std::ifstream in(path);
    std::string line, kept;
    size_t n = 0;
    while (n < lines && std::getline(in, line)) {
        if (in.eof()) break; // a last line without its newline is a partial write
        kept += line + "\n";
        n++;
    }
    in.close();
    if (n < lines)
        throw std::runtime_error(path + ": has fewer rows than the checkpoint says");
    std::ofstream out(path + ".tmp");
    out << kept;
    out.close();
    if (!out) throw std::runtime_error("cannot write " + path);
    sync_rename(path + ".tmp", path);
}

double imit_lr(const ImitTrainConfig& c, int epoch) {
    if (c.epochs <= 1) return c.lr;
    const double x = static_cast<double>(epoch - 1) / static_cast<double>(c.epochs - 1);
    return c.lr_final + 0.5 * (c.lr - c.lr_final) * (1.0 + std::cos(std::numbers::pi * x));
}

ImitTrainResult run_imit_training(const ImitTrainConfig& cfg, const std::string& root,
                                  bool verbose) {
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    std::filesystem::create_directories(cfg.out_dir);
    const std::vector<ImitMapData> train =
        load_imit_maps(cfg.train_maps, cfg.data_dir, cfg.labels, cfg.H, root);
    const std::vector<ImitMapData> val =
        load_imit_maps(cfg.val_maps, cfg.data_dir, cfg.labels, cfg.H, root);

    ImitModelConfig mc;
    mc.head = parse_imit_head(cfg.head);
    parse_imit_obs(cfg.obs, &mc.obs_dist_plane, &mc.obs_egocentric);
    mc.H = cfg.H;
    mc.seed = cfg.seed;
    mc.threads = cfg.threads;
    mc.arch = cfg.arch;
    mc.width = cfg.width;
    mc.fc = cfg.fc;
    ImitModel model(mc);
    torch::optim::Adam opt(model.parameters(), torch::optim::AdamOptions(cfg.lr));

    struct Ref {
        int map;
        const OracleSample* o;
    };
    std::vector<Ref> train_refs;
    ImitTrainResult res;
    for (size_t i = 0; i < train.size(); i++) {
        int64_t taken = 0;
        for (const OracleSample& o : train[i].data.samples) {
            if (o.heldout) {
                res.heldout_states += o.heldout == kHeldout;
                continue;
            }
            if (cfg.train_limit > 0 && taken >= cfg.train_limit) continue;
            taken++;
            train_refs.push_back(Ref{static_cast<int>(i), &o});
        }
    }
    for (const ImitMapData& d : val)
        res.val_states += static_cast<int64_t>(d.data.samples.size());
    res.train_states = static_cast<int64_t>(train_refs.size());
    res.parameters = model.num_parameters();
    if (train_refs.empty()) throw std::runtime_error("imit: no training states");
    if (verbose)
        std::fprintf(stderr,
                     "imit %s/%s seed %llu: %lld train states on %zu maps, %lld train-map "
                     "held-out, %lld validation-map states; %lld parameters\n",
                     cfg.head.c_str(), cfg.obs.c_str(), static_cast<unsigned long long>(cfg.seed),
                     static_cast<long long>(res.train_states), train.size(),
                     static_cast<long long>(res.heldout_states),
                     static_cast<long long>(res.val_states),
                     static_cast<long long>(res.parameters));

    const Provenance prov = provenance(root);
    const std::string extra = "labels=" + cfg.labels + "\nobs=" + cfg.obs + "\nseed=" +
                              std::to_string(cfg.seed) + "\n";
    // Opt-in resume: continue after the last finished epoch of out_dir/ckpt.pt.
    const std::string ckpt_path = cfg.out_dir + "/ckpt.pt";
    const std::string cfg_text = imit_train_config_text(cfg);
    int start_epoch = 0, resumes = 0;
    double elapsed_before = 0.0;
    std::string ckpt_meta;
    bool fell_back = false;
    const bool resumed =
        cfg.resume && load_imit_checkpoint(ckpt_path, model, opt, &ckpt_meta, &fell_back);
    if (cfg.resume && !resumed) imit_clear_resumes(cfg.out_dir);
    if (resumed) {
        if (imit_meta_get(ckpt_meta, "config") != imit_one_line(cfg_text))
            throw std::runtime_error("imit: " + ckpt_path + " was written with another config");
        start_epoch = std::stoi(imit_meta_get(ckpt_meta, "epoch"));
        // Recorded now, not with the next checkpoint: a start that is killed before it writes
        // a checkpoint is counted too.
        resumes = imit_record_resume(cfg.out_dir, "after epoch " + std::to_string(start_epoch),
                                     fell_back);
        elapsed_before = std::stod(imit_meta_get(ckpt_meta, "elapsed"));
        res.best_epoch = std::stoi(imit_meta_get(ckpt_meta, "best_epoch"));
        res.best_val_valid = std::stod(imit_meta_get(ckpt_meta, "best_val_valid"));
        truncate_text_file(cfg.out_dir + "/train_log.csv", static_cast<size_t>(start_epoch) + 2);
        if (verbose)
            std::fprintf(stderr, "imit: resuming after epoch %d (resume %d)\n", start_epoch,
                         resumes);
    }
    std::ofstream log(cfg.out_dir + "/train_log.csv",
                      resumed ? std::ios::app : std::ios::trunc);
    if (!resumed)
        log << "epoch,lr,train_loss,train_valid,heldout_valid,val_valid,val_regret,seconds\n";
    int stop_points = 0;
    auto stop_point = [&] {
        if (cfg.stop_after > 0 && ++stop_points >= cfg.stop_after)
            throw ImitStopped("imit: stopped at stop point " + std::to_string(stop_points));
    };
    auto checkpoint = [&](int epoch) {
        stop_point();
        if (!cfg.resume) return;
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.17g", res.best_val_valid);
        const double el =
            elapsed_before + std::chrono::duration<double>(clock::now() - t0).count();
        sync_path(cfg.out_dir + "/train_log.csv"); // the log row before its checkpoint
        save_imit_checkpoint(ckpt_path, model, opt,
                             "epoch=" + std::to_string(epoch) + "\nelapsed=" + std::to_string(el) +
                                 "\nbest_epoch=" + std::to_string(res.best_epoch) +
                                 "\nbest_val_valid=" + buf + "\nconfig=" + imit_one_line(cfg_text) + "\n");
        stop_point();
    };
    auto measure = [&](ImitEpochRow& row) {
        row.train_valid = pool(eval_states(model, train, cfg.monitor_per_group, 0)).valid_rate();
        row.heldout_valid = pool(eval_states(model, train, 0, 1)).valid_rate();
        const StateMetrics v = pool(eval_states(model, val));
        row.val_valid = v.valid_rate();
        row.val_regret = v.mean_regret();
    };
    auto record = [&](const ImitEpochRow& row) {
        log << row.epoch << ',' << row.lr << ',' << fmt(row.train_loss) << ','
            << fmt(row.train_valid) << ',' << fmt(row.heldout_valid) << ',' << fmt(row.val_valid)
            << ',' << fmt(row.val_regret) << ',' << fmt(row.seconds) << '\n';
        log.flush();
        if (verbose)
            std::fprintf(stderr,
                         "epoch %d: lr %.2e loss %.4f | valid: trained %.4f, train-map held-out "
                         "%.4f, validation maps %.4f (regret %.3f) (%.1fs)\n",
                         row.epoch, row.lr, row.train_loss, row.train_valid, row.heldout_valid,
                         row.val_valid, row.val_regret, row.seconds);
        res.epochs.push_back(row);
        if (row.epoch == 0 || row.val_valid > res.best_val_valid) {
            res.best_val_valid = row.val_valid;
            res.best_epoch = row.epoch;
            model.save(cfg.out_dir + "/best.pt", prov.summary(),
                       extra + "epoch=" + std::to_string(row.epoch) + "\n");
        }
    };
    if (!resumed) {
        ImitEpochRow row0;
        measure(row0);
        record(row0);
        checkpoint(0);
    }
    if (resumed) {
        // See imit_warm_up(): one discarded forward and backward pass before the first step.
        std::vector<ImitItem> wi;
        std::vector<const OracleSample*> wp;
        for (size_t b = 0; b < train_refs.size() && b < static_cast<size_t>(cfg.batch); b++) {
            wi.push_back(ImitItem{&train[static_cast<size_t>(train_refs[b].map)].maze,
                                  state_of(*train_refs[b].o, train_refs[b].o->t)});
            wp.push_back(train_refs[b].o);
        }
        const ObsBatch ob = encode_items(wi.data(), static_cast<int64_t>(wi.size()), cfg.H,
                                         mc.obs_dist_plane, mc.obs_egocentric, cfg.threads);
        imit_warm_up(model, opt, ob, optimal_mask(wp));
    }
    std::vector<size_t> order(train_refs.size());
    std::vector<ImitItem> items;
    std::vector<const OracleSample*> part;
    for (int e = start_epoch + 1; e <= cfg.epochs; e++) {
        const auto te = clock::now();
        const double lr = imit_lr(cfg, e);
        for (auto& g : opt.param_groups())
            static_cast<torch::optim::AdamOptions&>(g.options()).lr(lr);
        for (size_t i = 0; i < order.size(); i++)
            order[i] = i;
        Stream sh(stream_key("imit-shuffle", cfg.seed, static_cast<uint64_t>(e)));
        for (size_t i = order.size(); i > 1; i--)
            std::swap(order[i - 1], order[static_cast<size_t>(sh.uniform(i))]);
        Stream ts(stream_key("imit-train-t", cfg.seed, static_cast<uint64_t>(e)));
        double loss_sum = 0.0;
        for (size_t from = 0; from < order.size(); from += static_cast<size_t>(cfg.batch)) {
            const size_t cnt = std::min(static_cast<size_t>(cfg.batch), order.size() - from);
            items.clear();
            part.clear();
            for (size_t b = 0; b < cnt; b++) {
                const Ref& r = train_refs[order[from + b]];
                const int t = static_cast<int>(ts.uniform(static_cast<uint64_t>(cfg.H)));
                items.push_back(ImitItem{&train[static_cast<size_t>(r.map)].maze,
                                         state_of(*r.o, t)});
                part.push_back(r.o);
            }
            const ObsBatch ob = encode_items(items.data(), static_cast<int64_t>(cnt), cfg.H,
                                             mc.obs_dist_plane, mc.obs_egocentric, cfg.threads);
            opt.zero_grad();
            const auto logp = model.joint_logp(ob, static_cast<int64_t>(cnt));
            const auto loss = set_nll(logp, optimal_mask(part)).mean();
            loss.backward();
            opt.step();
            loss_sum += loss.item<double>() * static_cast<double>(cnt);
        }
        ImitEpochRow row;
        row.epoch = e;
        row.lr = lr;
        row.train_loss = loss_sum / static_cast<double>(order.size());
        if (cfg.eval_every <= 1 || e % cfg.eval_every == 0 || e == cfg.epochs) {
            measure(row);
        } else { // not measured (opt-in eval_every > 1): -1, never selected
            row.train_valid = row.heldout_valid = row.val_valid = row.val_regret = -1.0;
        }
        row.seconds = std::chrono::duration<double>(clock::now() - te).count();
        record(row);
        checkpoint(e);
    }
    model.save(cfg.out_dir + "/last.pt", prov.summary(),
               extra + "epoch=" + std::to_string(cfg.epochs) + "\n");
    res.wall_seconds =
        elapsed_before + std::chrono::duration<double>(clock::now() - t0).count();

    // Written last and renamed: the file marks a finished run.
    std::ofstream f(cfg.out_dir + "/train.txt.tmp");
    f << "# pm_imit train (results/imit/PROTOCOL.md)\n";
    f << "best_epoch=" << res.best_epoch << "\nbest_val_valid=" << fmt(res.best_val_valid) << "\n";
    f << "train_states=" << res.train_states << "\nheldout_states=" << res.heldout_states
      << "\nval_states=" << res.val_states << "\nparameters=" << res.parameters << "\n";
    f << "wall_seconds=" << fmt(res.wall_seconds) << "\n";
    if (cfg.resume) {
        f << "resumes=" << resumes << "\n";
        if (const int fb = imit_count_fallbacks(cfg.out_dir))
            f << "checkpoint_fallbacks=" << fb << "\n";
    }
    for (const ImitMapData& d : train)
        f << "train_map " << d.maze.name() << " " << d.maze.file_sha256() << "\n";
    for (const ImitMapData& d : val)
        f << "val_map " << d.maze.name() << " " << d.maze.file_sha256() << "\n";
    prov.write(f);
    f << "# config\n" << imit_train_config_text(cfg);
    f.close();
    sync_path(cfg.out_dir + "/last.pt"); // the model before the file that says "finished"
    sync_rename(cfg.out_dir + "/train.txt.tmp", cfg.out_dir + "/train.txt");
    return res;
}

// ---------------------------------------------------------------------------------------------
// Episodes

std::vector<std::pair<int, int>> load_start_times(const std::string& csv_path) {
    std::ifstream f(csv_path);
    if (!f) throw std::runtime_error("cannot read " + csv_path);
    std::string line, first_opp;
    std::getline(f, line); // header
    std::vector<std::pair<int, int>> out;
    while (std::getline(f, line)) {
        std::vector<std::string> c;
        std::istringstream ls(line);
        std::string cell;
        while (std::getline(ls, cell, ','))
            c.push_back(cell);
        if (c.size() < 9) throw std::runtime_error(csv_path + ": bad row: " + line);
        if (first_opp.empty()) first_opp = c[2];
        if (c[2] != first_opp) break;
        out.emplace_back(std::stoi(c[3]), std::stoi(c[5]));
    }
    return out;
}

void OracleMonitorPolicy::act(const Maze& m, const State& s, double eps, Stream& stream, int* out,
                              std::vector<float>* q) {
    inner_.act(m, s, eps, stream, out, q);
    counts.steps++;
    if (s.k != 2 || s.pac == s.ghost[0] || s.pac == s.ghost[1]) return;
    const JointEval e = ctx_.eval(s);
    if (e.T >= kSimInf) return;
    counts.forced++;
    const int j = out[0] + 4 * out[1];
    if (j < 0 || j > 15 || e.worst[j] < 0) return; // an illegal move: neither valid nor "lost"
    counts.valid += (e.optimal >> j) & 1;
    counts.lost += e.worst[j] >= kSimInf;
}

ImitEpisodeRow run_imit_episodes(const Maze& m, PacmanPolicy& pac, EvalPolicy& policy,
                                 const StartSet& starts, const std::vector<std::pair<int, int>>& T,
                                 int H, uint64_t eval_seed, int limit,
                                 std::vector<EpisodeRecord>* episodes,
                                 const OracleContext* oracle) {
    const auto t0 = std::chrono::steady_clock::now();
    EvalOptions eo;
    eo.H = H;
    eo.eps = 0.0;
    eo.seed = eval_seed;
    eo.limit = limit;
    OnPolicyCounts onp;
    EvalResult er;
    if (oracle) {
        OracleMonitorPolicy mon(policy, *oracle);
        er = evaluate(m, pac, mon, starts, eo);
        onp = mon.counts;
    } else {
        er = evaluate(m, pac, policy, starts, eo);
    }
    std::map<int, int> tmap(T.begin(), T.end());
    ImitEpisodeRow r;
    r.onpolicy = onp;
    r.policy = policy.name();
    r.map = m.name();
    r.opponent = pac.name();
    r.episodes = er.summary.episodes;
    r.captures = er.summary.captures;
    r.timeouts = er.summary.timeouts;
    r.capture_rate = er.summary.capture_rate;
    r.rmst = er.summary.rmst;
    double tsum = 0.0, esum = 0.0;
    for (const EpisodeRecord& e : er.episodes) {
        if (!e.captured) continue;
        tsum += e.T;
        const auto it = tmap.find(e.start_id);
        if (it == tmap.end() || it->second < 0) continue;
        r.excess_n++;
        esum += e.T - it->second;
        r.max_excess = std::max(r.max_excess, e.T - it->second);
    }
    r.mean_T_captured = r.captures ? tsum / r.captures : 0.0;
    r.mean_excess = r.excess_n ? esum / r.excess_n : 0.0;
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (episodes) *episodes = er.episodes;
    return r;
}

} // namespace pm

namespace pm {

torch::Tensor imit_set_nll(const torch::Tensor& logp, const torch::Tensor& optimal) {
    return -torch::logsumexp(logp.masked_fill(optimal.logical_not(), -1e9f), 1);
}

} // namespace pm
