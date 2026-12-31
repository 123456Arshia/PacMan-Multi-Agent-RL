"""Imitation-initialized distributional Double DQN variants on one device."""
from copy import deepcopy

import torch
from torch import nn
from flow_study.model import FlowQ, bellman_samples, matching_loss
from pursuit.gnn import GNNJointQ
from pursuit.rl import quantile_loss, GAMMA, legal_mask
from .model import HybridQ, hybrid_loss

HYBRID, QR, FLOW = POLICIES = ("gnn_warm_hybrid", "gnn_warm_qr", "gnn_warm_flow")


def network(policy, teacher=None):
    factories = {HYBRID: HybridQ, QR: lambda t: GNNJointQ(16, t), FLOW: FlowQ}
    return factories[policy](teacher)


class Agent:
    def __init__(self, policy, teacher, device):
        if teacher is None:
            raise ValueError("All three critics require a same-seed imitation teacher")
        self.device = torch.device(device)
        self.policy = policy
        self.online = network(policy, teacher).to(self.device)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=3e-4)
        self.updates = 0

    def objective(self, x, actions, nxt, reward, done):
        if self.policy == HYBRID:
            return hybrid_loss(self.online, self.target, x, actions, nxt, reward, done)
        rows = torch.arange(len(x), device=x.device)
        if self.policy == FLOW:
            y = bellman_samples(self.online, self.target, nxt, reward, done)
            return matching_loss(self.online.coefficients(x)[rows, actions], y)
        # Same QR-DQN objective as pursuit.rl, with indices and taus on the model device.
        with torch.no_grad():
            scores = self.online(nxt).squeeze(-1).masked_fill(~legal_mask(nxt), -torch.inf)
            z = self.target.distribution(nxt)[rows, scores.argmax(1)]
            y = reward[:, None] + GAMMA*z.masked_fill(done[:, None], 0.)
        return quantile_loss(self.online.distribution(x)[rows, actions], y)

    def update(self, minibatch):
        tensors = tuple(t.to(self.device) for t in minibatch)
        self.opt.zero_grad(set_to_none=True)
        loss = self.objective(*tensors)
        if loss.device.type != self.device.type:
            raise RuntimeError("Critic ran on an unexpected device")
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5., error_if_nonfinite=True)
        self.opt.step()
        self.updates += 1
        if self.updates % 100 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.detach()

    def verify_device(self):
        """Check actual gradients, weights and Adam moments, excluding the CPU step counter."""
        for param in self.online.parameters():
            tensors = (param, param.grad, self.opt.state[param]["exp_avg"],
                       self.opt.state[param]["exp_avg_sq"])
            if any(t is None or t.device.type != self.device.type for t in tensors):
                raise RuntimeError("Incorrect training device for gradients or optimizer state")
        return next(self.online.parameters()).device.type


class Inference:
    """Run neural inference on the requested device and feed the CPU simulator."""
    def __init__(self, model, device):
        self.model = model
        self.device = device

    @torch.no_grad()
    def __call__(self, x):
        return self.model(x.to(self.device)).cpu()
