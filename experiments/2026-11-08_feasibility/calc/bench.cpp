// Task 2 benchmark: one Double-DQN optimizer update for k ghosts, B=64 joint transitions.
// Usage: ./bench <arch a|b|c> <layout shared|indep> <threads> [k=2] [min_iters=200] [what=update|act|rebuild|params]
// Output: one line "RESULT key=value ..." per measurement.
#include <torch/torch.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using clk = std::chrono::steady_clock;
static double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }

constexpr int64_t C = 5, H = 20, W = 29, CTX = 11, NA = 4;

struct NetImpl : torch::nn::Module {
  char arch;
  torch::nn::Conv2d c1{nullptr}, c2{nullptr}, c3{nullptr};
  torch::nn::Linear f1{nullptr}, f2{nullptr}, v{nullptr}, a{nullptr};
  explicit NetImpl(char ar) : arch(ar) {
    using namespace torch::nn;
    int64_t hid;
    if (arch == 'a') {
      c1 = register_module("c1", Conv2d(Conv2dOptions(C, 16, 3).stride(1).padding(1)));
      c2 = register_module("c2", Conv2d(Conv2dOptions(16, 32, 3).stride(2).padding(1)));
      c3 = register_module("c3", Conv2d(Conv2dOptions(32, 32, 3).stride(2).padding(1)));
      hid = 128;
      f1 = register_module("f1", Linear(1280 + CTX, hid));
    } else if (arch == 'b') {
      c1 = register_module("c1", Conv2d(Conv2dOptions(C, 16, 3).stride(2).padding(1)));
      c2 = register_module("c2", Conv2d(Conv2dOptions(16, 32, 3).stride(2).padding(1)));
      hid = 64;
      f1 = register_module("f1", Linear(32 * 5 * 8 + CTX, hid));
    } else {
      hid = 256;
      f1 = register_module("f1", Linear(C * H * W + CTX, hid));
      f2 = register_module("f2", Linear(hid, hid));
    }
    v = register_module("v", Linear(hid, 1));
    a = register_module("a", Linear(hid, NA));
  }
  torch::Tensor trunk(const torch::Tensor& x) {
    if (arch == 'a') {
      auto h = torch::relu(c1->forward(x));
      h = torch::relu(c2->forward(h));
      h = torch::relu(c3->forward(h));
      return h.flatten(1);
    } else if (arch == 'b') {
      auto h = torch::relu(c1->forward(x));
      h = torch::relu(c2->forward(h));
      return h.flatten(1);
    }
    return x.flatten(1);
  }
  torch::Tensor forward(const torch::Tensor& x, const torch::Tensor& u) {
    auto h = torch::cat({trunk(x), u}, 1);
    h = torch::relu(f1->forward(h));
    if (arch == 'c') h = torch::relu(f2->forward(h));
    auto V = v->forward(h);
    auto A = a->forward(h);
    return V + A - A.mean(1, true);  // dueling, mean over all 4 actions
  }
};
TORCH_MODULE(Net);

static int64_t nparams(Net& n) {
  int64_t s = 0;
  for (auto& p : n->parameters()) s += p.numel();
  return s;
}
static void hard_copy(Net& src, Net& dst) {
  torch::NoGradGuard ng;
  auto ps = src->parameters(), pd = dst->parameters();
  for (size_t i = 0; i < ps.size(); ++i) pd[i].copy_(ps[i]);
  for (auto& p : dst->parameters()) p.set_requires_grad(false);
}

// Joint batch: B transitions x k ghosts, flattened N = B*k in [b][ghost] order.
struct JB {
  torch::Tensor s, u, s2, u2, act, legal2, r, d;  // s:[N,C,H,W] act:[B,k] legal2:[N,4] r,d:[B]
};
static JB make_batch(int64_t B, int64_t k) {
  JB b;
  int64_t N = B * k;
  b.s = (torch::rand({N, C, H, W}) < 0.3).to(torch::kFloat);
  b.u = torch::rand({N, CTX});
  b.s2 = (torch::rand({N, C, H, W}) < 0.3).to(torch::kFloat);
  b.u2 = torch::rand({N, CTX});
  b.act = torch::randint(0, NA, {B, k}, torch::kLong);
  auto legal = torch::rand({N, NA}) < 0.6;
  legal.index_put_({torch::indexing::Slice(), 0}, true);
  b.legal2 = legal;
  b.r = torch::randn({B}) * 0.1;
  b.d = (torch::rand({B}) < 0.05).to(torch::kFloat);
  return b;
}
// per-ghost slice (contiguous copy, built outside the timed region)
static JB ghost_slice(const JB& j, int64_t B, int64_t k, int64_t g) {
  JB o;
  auto idx = torch::arange(B, torch::kLong) * k + g;
  o.s = j.s.index_select(0, idx).contiguous();
  o.u = j.u.index_select(0, idx).contiguous();
  o.s2 = j.s2.index_select(0, idx).contiguous();
  o.u2 = j.u2.index_select(0, idx).contiguous();
  o.act = j.act.select(1, g).unsqueeze(1).contiguous();
  o.legal2 = j.legal2.index_select(0, idx).contiguous();
  o.r = j.r;
  o.d = j.d;
  return o;
}

static const double GAMMA = 0.99;

// VDN-style shared update on a joint batch with kk ghosts per row (kk=1 for an independent net).
static float dqn_update(Net& on, Net& tg, torch::optim::Adam& opt, const JB& b, int64_t B, int64_t kk) {
  auto q = on->forward(b.s, b.u).view({B, kk, NA});
  auto qtot = q.gather(2, b.act.unsqueeze(2)).squeeze(2).sum(1);
  torch::Tensor y;
  {
    torch::NoGradGuard ng;
    auto qn = on->forward(b.s2, b.u2).masked_fill(b.legal2.logical_not(), -1e9);
    auto astar = qn.argmax(1).view({B, kk, 1});
    auto qt = tg->forward(b.s2, b.u2).view({B, kk, NA}).gather(2, astar).squeeze(2).sum(1);
    y = b.r + GAMMA * (1.0 - b.d) * qt;
  }
  auto loss = torch::nn::functional::huber_loss(qtot, y);
  opt.zero_grad();
  loss.backward();
  torch::nn::utils::clip_grad_norm_(on->parameters(), 10.0);
  opt.step();
  return loss.item<float>();
}

int main(int argc, char** argv) {
  char arch = argc > 1 ? argv[1][0] : 'a';
  std::string layout = argc > 2 ? argv[2] : "shared";
  int threads = argc > 3 ? std::stoi(argv[3]) : 1;
  int64_t k = argc > 4 ? std::stoll(argv[4]) : 2;
  int min_iters = argc > 5 ? std::stoi(argv[5]) : 200;
  std::string what = argc > 6 ? argv[6] : "update";
  torch::set_num_threads(threads);
  torch::manual_seed(0);
  const int64_t B = 64;

  int nnets = layout == "indep" ? (int)k : 1;
  std::vector<Net> on, tg;
  std::vector<std::unique_ptr<torch::optim::Adam>> opts;
  for (int i = 0; i < nnets; ++i) {
    on.emplace_back(arch);
    tg.emplace_back(arch);
    hard_copy(on.back(), tg.back());
    opts.emplace_back(std::make_unique<torch::optim::Adam>(on.back()->parameters(), torch::optim::AdamOptions(1e-4)));
  }

  if (what == "params") {
    std::printf("RESULT arch=%c params_per_net=%lld\n", arch, (long long)nparams(on[0]));
    for (auto& np : on[0]->named_parameters())
      std::printf("  %s %lld\n", np.key().c_str(), (long long)np.value().numel());
    return 0;
  }

  if (what == "update") {
    std::vector<JB> jbs;
    std::vector<std::vector<JB>> gbs;
    for (int i = 0; i < 6; ++i) {
      jbs.push_back(make_batch(B, k));
      std::vector<JB> v;
      for (int64_t g = 0; g < k; ++g) v.push_back(ghost_slice(jbs.back(), B, k, g));
      gbs.push_back(v);
    }
    auto one = [&](int i) {
      float l = 0;
      if (layout == "shared") {
        l = dqn_update(on[0], tg[0], *opts[0], jbs[i % jbs.size()], B, k);
      } else {
        for (int64_t g = 0; g < k; ++g) l += dqn_update(on[g], tg[g], *opts[g], gbs[i % gbs.size()][g], B, 1);
      }
      return l;
    };
    for (int i = 0; i < 20; ++i) one(i);  // warm-up
    // timed: >= min_iters iterations and >= 3 s, in 4 equal blocks
    std::vector<double> block_ms;
    int it_total = 0;
    double tot = 0;
    int per_block = std::max(1, min_iters / 4);
    auto T0 = clk::now();
    while (it_total < min_iters || tot < 3.0) {
      auto t0 = clk::now();
      for (int i = 0; i < per_block; ++i) one(it_total + i);
      auto t1 = clk::now();
      block_ms.push_back(1000.0 * secs(t0, t1) / per_block);
      it_total += per_block;
      tot = secs(T0, t1);
    }
    std::vector<double> sb = block_ms;
    std::sort(sb.begin(), sb.end());
    std::printf("RESULT what=update arch=%c layout=%s threads=%d k=%lld iters=%d total_s=%.3f ms_mean=%.3f ms_block_min=%.3f ms_block_med=%.3f ms_block_max=%.3f\n",
                arch, layout.c_str(), threads, (long long)k, it_total, tot, 1000.0 * tot / it_total, sb.front(),
                sb[sb.size() / 2], sb.back());
    return 0;
  }

  if (what == "act") {
    torch::NoGradGuard ng;
    for (int64_t kg : {2, 4}) {
      auto x = (torch::rand({kg, C, H, W}) < 0.3).to(torch::kFloat);
      auto u = torch::rand({kg, CTX});
      auto legal = torch::rand({kg, NA}) < 0.7;
      legal.index_put_({torch::indexing::Slice(), 0}, true);
      std::vector<Net> anets;
      // shared: one forward on [kg,...]; indep: kg forwards on [1,...] (re-use nets cyclically)
      auto act_once = [&]() {
        int64_t s = 0;
        if (layout == "shared") {
          auto q = on[0]->forward(x, u).masked_fill(legal.logical_not(), -1e9).argmax(1);
          auto acc = q.accessor<int64_t, 1>();
          for (int64_t g = 0; g < kg; ++g) s += acc[g];
        } else {
          for (int64_t g = 0; g < kg; ++g) {
            auto q = on[g % on.size()]->forward(x.narrow(0, g, 1), u.narrow(0, g, 1))
                         .masked_fill(legal.narrow(0, g, 1).logical_not(), -1e9)
                         .argmax(1);
            s += q.item<int64_t>();
          }
        }
        return s;
      };
      for (int i = 0; i < 200; ++i) act_once();
      int n = 0;
      int64_t sink = 0;
      auto t0 = clk::now();
      while (n < 3000 || secs(t0, clk::now()) < 2.0) {
        sink += act_once();
        ++n;
      }
      double s = secs(t0, clk::now());
      std::printf("RESULT what=act arch=%c layout=%s threads=%d ghosts=%lld calls=%d ms_per_joint_step=%.4f sink=%lld\n",
                  arch, layout.c_str(), threads, (long long)kg, n, 1000.0 * s / n, (long long)sink);
    }
    return 0;
  }

  if (what == "rebuild") {
    // Proxy for rebuilding observations from compact replay entries into float tensors:
    // walls plane memcpy + 4 zeroed planes + up to (1 + 1 + k-1) cell writes + 11 context values,
    // for s_t and s_{t+1}, all B*k ghost observations, plus 4-entry legal masks via table lookup.
    std::mt19937 rng(1);
    std::vector<float> walls(H * W);
    for (auto& w : walls) w = (rng() % 3 == 0) ? 1.f : 0.f;
    std::vector<uint8_t> legal_tab(H * W);
    for (auto& l : legal_tab) l = rng() & 15;
    struct E { uint16_t pac[2]; uint16_t gh[2][4]; uint8_t lm[2]; uint16_t t; };
    std::vector<E> mem(100000);
    for (auto& e : mem) {
      for (int s = 0; s < 2; ++s) {
        e.pac[s] = rng() % (H * W);
        for (int g = 0; g < 4; ++g) e.gh[s][g] = rng() % (H * W);
        e.lm[s] = rng() % 5;
      }
      e.t = rng() % 500;
    }
    const int64_t N = B * k;
    auto xs = torch::empty({2, N, C, H, W});
    auto us = torch::empty({2, N, CTX});
    auto lg = torch::empty({2, N, NA}, torch::kBool);
    auto build = [&]() {
      float* X = xs.data_ptr<float>();
      float* U = us.data_ptr<float>();
      bool* L = lg.data_ptr<bool>();
      for (int64_t b = 0; b < B; ++b) {
        const E& e = mem[rng() % mem.size()];
        for (int s = 0; s < 2; ++s)
          for (int64_t g = 0; g < k; ++g) {
            int64_t o = (s * N + b * k + g);
            float* x = X + o * C * H * W;
            std::memcpy(x, walls.data(), sizeof(float) * H * W);
            std::memset(x + H * W, 0, sizeof(float) * 4 * H * W);
            x[1 * H * W + e.pac[s]] = 1.f;
            x[2 * H * W + e.gh[s][g]] = 1.f;
            for (int64_t q = 0; q < k; ++q)
              if (q != g) x[3 * H * W + e.gh[s][q]] += 1.f / 3.f;
            float* u = U + o * CTX;
            std::memset(u, 0, sizeof(float) * CTX);
            u[g] = 1.f;
            u[4] = k / 4.f;
            u[5] = (500 - e.t - s) / 500.f;
            u[6 + e.lm[s]] = 1.f;
            uint8_t lt = legal_tab[e.gh[s][g]];
            for (int a = 0; a < 4; ++a) L[o * NA + a] = (lt >> a) & 1;
          }
      }
    };
    for (int i = 0; i < 20; ++i) build();
    int n = 0;
    auto t0 = clk::now();
    while (n < 500 || secs(t0, clk::now()) < 2.0) {
      build();
      ++n;
    }
    double s = secs(t0, clk::now());
    std::printf("RESULT what=rebuild k=%lld B=%lld ms_per_batch=%.4f checksum=%.1f\n", (long long)k, (long long)B,
                1000.0 * s / n, xs.sum().item<float>());
    return 0;
  }
  return 1;
}
