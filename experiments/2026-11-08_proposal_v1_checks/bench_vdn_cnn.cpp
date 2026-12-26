// Benchmark of the proposal_v1 ghost Q-network and one VDN Double-DQN update.
// Usage: ./bench <num_threads> [mode]
//   mode = "all" (default): shapes + param count + update timing (+ acting timing if threads==1)
#include <torch/torch.h>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

struct QNetImpl : torch::nn::Module {
  torch::nn::Conv2d c1{nullptr}, c2{nullptr}, c3{nullptr};
  torch::nn::Linear fc{nullptr}, v{nullptr}, a{nullptr};
  int64_t flat_dim = 0;
  QNetImpl(int64_t H, int64_t W) {
    c1 = register_module("c1", torch::nn::Conv2d(torch::nn::Conv2dOptions(5, 16, 3).stride(1).padding(1)));
    c2 = register_module("c2", torch::nn::Conv2d(torch::nn::Conv2dOptions(16, 32, 3).stride(2).padding(1)));
    c3 = register_module("c3", torch::nn::Conv2d(torch::nn::Conv2dOptions(32, 32, 3).stride(2).padding(1)));
    // dry forward to derive the flattened size
    {
      torch::NoGradGuard ng;
      auto z = conv(torch::zeros({1, 5, H, W}));
      flat_dim = z.size(1);
    }
    fc = register_module("fc", torch::nn::Linear(flat_dim + 6, 128));
    v = register_module("v", torch::nn::Linear(128, 1));
    a = register_module("a", torch::nn::Linear(128, 4));
  }
  torch::Tensor conv(torch::Tensor x) {
    x = torch::relu(c1->forward(x));
    x = torch::relu(c2->forward(x));
    x = torch::relu(c3->forward(x));
    return x.flatten(1);
  }
  torch::Tensor forward(torch::Tensor x, torch::Tensor ctx) {
    auto h = torch::cat({conv(x), ctx}, 1);
    h = torch::relu(fc->forward(h));
    auto V = v->forward(h);
    auto A = a->forward(h);
    return V + A - A.mean(1, true);
  }
};
TORCH_MODULE(QNet);

static int64_t count_params(torch::nn::Module& m) {
  int64_t n = 0;
  for (auto& p : m.parameters())
    if (p.requires_grad()) n += p.numel();
  return n;
}

static std::string shp(const torch::Tensor& t) {
  std::string s = "[";
  for (int64_t i = 0; i < t.dim(); ++i) s += (i ? "," : "") + std::to_string(t.size(i));
  return s + "]";
}

static torch::Tensor convshape(QNet& net, torch::Tensor x) {
  torch::NoGradGuard ng;
  auto h1 = torch::relu(net->c1->forward(x));
  auto h2 = torch::relu(net->c2->forward(h1));
  auto h3 = torch::relu(net->c3->forward(h2));
  std::printf("    conv1 %s conv2 %s conv3 %s flat %lld\n", shp(h1).c_str(), shp(h2).c_str(),
              shp(h3).c_str(), (long long)h3.flatten(1).size(1));
  return h3;
}

struct Batch {
  torch::Tensor s, cs, s2, cs2, act, active, active2, legal2, r, d;
};

int main(int argc, char** argv) {
  int threads = argc > 1 ? std::stoi(argv[1]) : 1;
  torch::set_num_threads(threads);
  torch::manual_seed(0);
  const int64_t H = 20, W = 29;  // real maze orientation: 20 rows x 29 cols
  const int64_t B = 64, G = 4, N = B * G;
  const double gamma = 0.99;

  QNet online(H, W), target(H, W);
  // copy weights
  {
    torch::NoGradGuard ng;
    auto po = online->parameters();
    auto pt = target->parameters();
    for (size_t i = 0; i < po.size(); ++i) pt[i].copy_(po[i]);
  }
  for (auto& p : target->parameters()) p.set_requires_grad(false);

  std::printf("threads=%d (torch::get_num_threads=%d)\n", threads, torch::get_num_threads());
  std::printf("flat_dim (from dry forward on [1,5,%lld,%lld]) = %lld\n", (long long)H, (long long)W,
              (long long)online->flat_dim);
  std::printf("trainable params (online) = %lld\n", (long long)count_params(*online));
  for (auto& np : online->named_parameters())
    std::printf("    %-10s %s %lld\n", np.key().c_str(), shp(np.value()).c_str(), (long long)np.value().numel());

  // shape checks for both orientations
  {
    torch::NoGradGuard ng;
    auto ctx = torch::randn({N, 6});
    for (auto hw : std::vector<std::pair<int64_t, int64_t>>{{20, 29}, {29, 20}}) {
      auto x = torch::randn({N, 5, hw.first, hw.second});
      std::printf("input %s:\n", shp(x).c_str());
      auto h3 = convshape(online, x);
      if (h3.flatten(1).size(1) == online->flat_dim) {
        auto q = online->forward(x, ctx);
        std::printf("    q %s\n", shp(q).c_str());
      } else {
        std::printf("    flat size mismatch with Linear input; forward skipped\n");
      }
    }
  }

  torch::optim::Adam opt(online->parameters(), torch::optim::AdamOptions(1e-4));

  // Pre-generate a few random batches (generation is outside the timed region).
  std::vector<Batch> batches;
  for (int k = 0; k < 8; ++k) {
    Batch b;
    b.s = torch::rand({N, 5, H, W}).round();
    b.cs = torch::rand({N, 6});
    b.s2 = torch::rand({N, 5, H, W}).round();
    b.cs2 = torch::rand({N, 6});
    b.act = torch::randint(0, 4, {B, G}, torch::kLong);
    b.active = (torch::rand({B, G}) < 0.9).to(torch::kFloat);
    b.active2 = b.active * (torch::rand({B, G}) < 0.95).to(torch::kFloat);
    auto legal = torch::rand({N, 4}) < 0.6;
    legal.index_put_({torch::indexing::Slice(), 0}, true);  // at least one legal action
    b.legal2 = legal;
    b.r = torch::randn({B});
    b.d = (torch::rand({B}) < 0.05).to(torch::kFloat);
    batches.push_back(b);
  }

  auto update = [&](const Batch& b) {
    // online Q(s_t, a_t) summed over active ghosts
    auto q = online->forward(b.s, b.cs).view({B, G, 4});
    auto q_taken = q.gather(2, b.act.unsqueeze(2)).squeeze(2);  // [B,G]
    auto q_tot = (q_taken * b.active).sum(1);                    // [B]
    torch::Tensor y;
    {
      torch::NoGradGuard ng;
      auto qn = online->forward(b.s2, b.cs2);  // [N,4]
      qn = qn.masked_fill(b.legal2.logical_not(), -1e9);
      auto astar = qn.argmax(1).view({B, G, 1});
      auto qt = target->forward(b.s2, b.cs2).view({B, G, 4});
      auto qt_sel = qt.gather(2, astar).squeeze(2);  // [B,G]
      y = b.r + gamma * (1.0 - b.d) * (qt_sel * b.active2).sum(1);
    }
    auto loss = torch::nn::functional::huber_loss(q_tot, y);
    opt.zero_grad();
    loss.backward();
    torch::nn::utils::clip_grad_norm_(online->parameters(), 10.0);
    opt.step();
    return loss;
  };

  using clk = std::chrono::steady_clock;
  for (int i = 0; i < 20; ++i) update(batches[i % batches.size()]);
  const int iters = 300;
  float lastloss = 0;
  auto t0 = clk::now();
  for (int i = 0; i < iters; ++i) lastloss = update(batches[i % batches.size()]).item<float>();
  auto t1 = clk::now();
  double sec = std::chrono::duration<double>(t1 - t0).count();
  std::printf("UPDATE threads=%d iters=%d total_s=%.3f ms_per_update=%.3f updates_per_s=%.2f (last loss %.4f)\n",
              threads, iters, sec, 1000.0 * sec / iters, iters / sec, lastloss);

  // acting inference: 4 ghost observations
  {
    torch::NoGradGuard ng;
    auto x = torch::rand({G, 5, H, W}).round();
    auto c = torch::rand({G, 6});
    auto legal = torch::ones({G, 4}, torch::kBool);
    for (int i = 0; i < 200; ++i) online->forward(x, c);
    const int n = 5000;
    int64_t sink = 0;
    auto a0 = clk::now();
    for (int i = 0; i < n; ++i) {
      auto qa = online->forward(x, c).masked_fill(legal.logical_not(), -1e9);
      sink += qa.argmax(1)[0].item<int64_t>();
    }
    auto a1 = clk::now();
    double s = std::chrono::duration<double>(a1 - a0).count();
    std::printf("ACT threads=%d calls=%d ms_per_call=%.4f (incl. masked argmax + item) sink=%lld\n", threads, n,
                1000.0 * s / n, (long long)sink);
  }
  return 0;
}
