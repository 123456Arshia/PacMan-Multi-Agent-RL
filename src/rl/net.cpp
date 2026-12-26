#include "net.hpp"

#include "obs.hpp"

#include <limits>
#include <stdexcept>

namespace pm {

std::string net_shape_of(bool dist_plane, int width, int fc, bool combine_max) {
    if (width == 1 && fc == 64 && !combine_max) return net_shape(dist_plane);
    return "cnnlite-dueling-v1x in=" + std::to_string(dist_plane ? kObsPlanesDist : kObsPlanes) +
           "x20x29+6 width=" + std::to_string(width) + " fc=" + std::to_string(fc) +
           " combine=" + (combine_max ? "max" : "mean");
}

DuelingNetImpl::DuelingNetImpl(int in_planes, int width, int fc_w)
    : in_planes_(in_planes), width_(width), fc_width_(fc_w) {
    using namespace torch::nn;
    if (in_planes != kObsPlanes && in_planes != kObsPlanesDist)
        throw std::invalid_argument("DuelingNet: in_planes must be 6 or 7");
    if (width < 1 || width > 16 || fc_w < 8 || fc_w > 4096)
        throw std::invalid_argument("DuelingNet: width must be 1..16 and fc 8..4096");
    const int c1 = 16 * width, c2 = 32 * width;
    conv1 = register_module("conv1", Conv2d(Conv2dOptions(in_planes, c1, 3).stride(2).padding(1)));
    conv2 = register_module("conv2", Conv2d(Conv2dOptions(c1, c2, 3).stride(2).padding(1)));
    fc = register_module("fc", Linear(c2 * 5 * 8 + kObsCtx, fc_w));
    value = register_module("value", Linear(fc_w, 1));
    advantage = register_module("advantage", Linear(fc_w, kNumGhostActions));
}

torch::Tensor DuelingNetImpl::features(const torch::Tensor& planes, const torch::Tensor& ctx) {
    auto h = torch::relu(conv1->forward(planes));
    h = torch::relu(conv2->forward(h));
    h = torch::cat({h.flatten(1), ctx}, 1);
    return torch::relu(fc->forward(h));
}

std::pair<torch::Tensor, torch::Tensor> DuelingNetImpl::streams(const torch::Tensor& planes,
                                                                const torch::Tensor& ctx) {
    const auto h = features(planes, ctx);
    return {value->forward(h), advantage->forward(h)};
}

torch::Tensor dueling_combine_max(const torch::Tensor& v, const torch::Tensor& a,
                                  const torch::Tensor& legal, double beta) {
    const auto masked = a.masked_fill(legal.logical_not(), -std::numeric_limits<float>::infinity());
    const auto max_legal = std::get<0>(masked.max(1, true));
    return v + beta * (a - max_legal);
}

torch::Tensor dueling_combine(const torch::Tensor& v, const torch::Tensor& a,
                              const torch::Tensor& legal) {
    const auto legal_f = legal.to(a.scalar_type());
    const auto mean_legal = (a * legal_f).sum(1, true) / legal_f.sum(1, true);
    return v + a - mean_legal;
}

torch::Tensor DuelingNetImpl::forward(const torch::Tensor& planes, const torch::Tensor& ctx,
                                      const torch::Tensor& legal) {
    auto [v, a] = streams(planes, ctx);
    return dueling_combine(v, a, legal);
}

int64_t count_parameters(const torch::nn::Module& m) {
    int64_t s = 0;
    for (const auto& p : m.parameters())
        s += p.numel();
    return s;
}

void copy_parameters(const torch::nn::Module& src, torch::nn::Module& dst) {
    torch::NoGradGuard ng;
    const auto ps = src.named_parameters(true);
    auto pd = dst.named_parameters(true);
    if (ps.size() != pd.size()) throw std::runtime_error("copy_parameters: shape mismatch");
    for (const auto& kv : ps) {
        auto* t = pd.find(kv.key());
        if (!t || !t->sizes().equals(kv.value().sizes()))
            throw std::runtime_error("copy_parameters: mismatch at " + kv.key());
        t->copy_(kv.value());
    }
    const auto bs = src.named_buffers(true);
    auto bd = dst.named_buffers(true);
    for (const auto& kv : bs) {
        auto* t = bd.find(kv.key());
        if (!t) throw std::runtime_error("copy_parameters: missing buffer " + kv.key());
        t->copy_(kv.value());
    }
}

} // namespace pm
