// CNN-lite dueling network (EXPERIMENT_PLAN 3.4): 88,213 parameters with the 6-plane observation,
// 88,357 with the distance plane (obs_dist_plane=1: 7 input planes, conv1 has 7*9*16 + 16 = 1,024
// parameters instead of 880; nothing else changes).
//
//   conv 3x3 6->16 stride 2 pad 1, ReLU      -> 16 x 10 x 15   (880; 7->16: 1,024)
//   conv 3x3 16->32 stride 2 pad 1, ReLU     -> 32 x 5 x 8     (4,640)
//   flatten (1280), concat ctx (6)           -> 1286
//   fc 1286->64, ReLU                                          (82,368)
//   V: 64->1, A: 64->4                                         (65, 260)
//   Q = V + A - mean over LEGAL actions of A
//
// Illegal entries of Q are finite and are not masked in the output; masking is applied when an
// action is selected.
#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <string>
#include <utility>

namespace pm {

inline constexpr int64_t kNetParameters = 88213;     // 6 input planes
inline constexpr int64_t kNetParametersDist = 88357; // 7 input planes (distance plane)
// Identifies the architecture; stored in snapshots and checked when loading. kNetShape (6 planes)
// is the string of every snapshot written before the distance plane existed.
inline constexpr const char* kNetShape =
    "cnnlite-dueling-v1 in=6x20x29+6 conv3x3(6>16,s2,p1) conv3x3(16>32,s2,p1) fc(1286>64) "
    "V(64>1) A(64>4) legal-mean";
inline constexpr const char* kNetShapeDist =
    "cnnlite-dueling-v1 in=7x20x29+6 conv3x3(7>16,s2,p1) conv3x3(16>32,s2,p1) fc(1286>64) "
    "V(64>1) A(64>4) legal-mean";
inline constexpr const char* net_shape(bool dist_plane) {
    return dist_plane ? kNetShapeDist : kNetShape;
}
inline constexpr int64_t net_parameters(bool dist_plane) {
    return dist_plane ? kNetParametersDist : kNetParameters;
}

// Opt-in variants (results/rlinit/PROTOCOL.md). With width = 1, fc = 64 and the mean combine the
// network, its parameter order and the shape string are exactly the ones above.
//   width  channel multiplier: conv channels 16*width and 32*width
//   fc     width of the fully connected layer
//   combine "max":  Q(o, a) = V(o) + beta * (A(o, a) - max over LEGAL a' of A(o, a'))
//          (dueling_combine_max). beta > 0 is a fixed scale stored next to the network, not a
//          trained parameter. The greedy action is the legal argmax of A whatever V and beta are,
//          and Q(o, greedy) = V(o).
// Shape string of a variant: "cnnlite-dueling-v1x in=<planes>x20x29+6 width=<w> fc=<f>
// combine=<mean|max>".
std::string net_shape_of(bool dist_plane, int width, int fc, bool combine_max);

struct DuelingNetImpl : torch::nn::Module {
    // in_planes: observation planes (obs_planes(dist_plane): 6, or 7 with the distance plane).
    // The parameters are created in the same order whatever in_planes is, so the default builds
    // exactly the network that existed before the distance plane.
    // width, fc: the opt-in variants above (channels 16*width, 32*width; FC width fc).
    explicit DuelingNetImpl(int in_planes = 6, int width = 1, int fc = 64);

    // planes [B,in_planes,20,29] float, ctx [B,6] float, legal [B,4] bool (at least one true per
    // row). Returns Q [B,4].
    torch::Tensor forward(const torch::Tensor& planes, const torch::Tensor& ctx,
                          const torch::Tensor& legal);
    // The two dueling streams before combination: V [B,1], A [B,4].
    std::pair<torch::Tensor, torch::Tensor> streams(const torch::Tensor& planes,
                                                    const torch::Tensor& ctx);
    // The features after the fully connected layer and its ReLU: [B, fc].
    torch::Tensor features(const torch::Tensor& planes, const torch::Tensor& ctx);

    int in_planes() const { return in_planes_; }
    int width() const { return width_; }
    int fc_width() const { return fc_width_; }

    torch::nn::Conv2d conv1{nullptr}, conv2{nullptr};
    torch::nn::Linear fc{nullptr}, value{nullptr}, advantage{nullptr};

private:
    int in_planes_ = 6;
    int width_ = 1, fc_width_ = 64;
};
TORCH_MODULE(DuelingNet);

// Combines dueling streams: V + A - (sum of A over legal) / (number of legal).
torch::Tensor dueling_combine(const torch::Tensor& v, const torch::Tensor& a,
                              const torch::Tensor& legal);

// The max combine: V + beta * (A - max of A over legal). legal [B,4] bool, at least one true per
// row.
torch::Tensor dueling_combine_max(const torch::Tensor& v, const torch::Tensor& a,
                                  const torch::Tensor& legal, double beta);

int64_t count_parameters(const torch::nn::Module& m);

// dst <- src for every parameter and buffer (no autograd history); dst's parameters keep their
// requires_grad flags.
void copy_parameters(const torch::nn::Module& src, torch::nn::Module& dst);

} // namespace pm
