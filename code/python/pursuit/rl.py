"""Centralized joint-action Double DQN and quantile regression on graph features."""
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .policy import network

FEATURES = 43
METHODS = ("dqn", "qr", "warm_qr")
BASE_RL = ("dqn", "warm_dqn", "qr", "warm_qr")
RL_VARIANTS = BASE_RL + tuple("gnn_" + name for name in BASE_RL)
QUANTILES = 16
GAMMA = 0.99
KAPPA = 0.1


def legal_mask(x):
    # The first feature is nearest distance / 10. It is positive on every
    # nonterminal state. Encoded illegal actions and terminal padding are zero.
    return x[..., 0] > 0


def expand_head(model, count, scale):
    original = model[-1]
    output = nn.Linear(original.in_features, count)
    with torch.no_grad():
        output.weight.copy_(original.weight.expand(count, -1) * scale)
        output.bias.copy_(original.bias.expand(count) * scale)
    model[-1] = output


class JointQ(nn.Module):
    """One distribution per move pair, or one scalar for the DQN condition."""

    def __init__(self, method, teacher=None):
        super().__init__()
        if method not in BASE_RL:
            raise ValueError(method)
        self.count = 1 if method.endswith("dqn") else QUANTILES
        self.advantage = network(FEATURES)
        self.value = network(FEATURES)
        if teacher is not None:
            if not method.startswith("warm_"):
                raise ValueError("Only warm methods accept an imitation initializer")
            self.advantage.load_state_dict(teacher.state_dict())
        expand_head(self.advantage, self.count, 0.025 if teacher is not None else 1.0)
        expand_head(self.value, self.count, 1.0)

    def distribution(self, x):
        legal = legal_mask(x).unsqueeze(-1)
        weights = legal.float() / legal.sum(1, keepdim=True).clamp_min(1)
        value = self.value((x * weights).sum(1, keepdim=True))
        advantage = self.advantage(x)
        return value + advantage - (weights * advantage).sum(1, keepdim=True)

    def forward(self, x):
        return self.distribution(x).mean(-1, keepdim=True)


def quantile_loss(pred, target):
    """Mean pairwise quantile Huber loss using midpoint quantiles and /kappa scaling."""
    n = pred.size(-1)
    tau = (torch.arange(n, device=pred.device, dtype=pred.dtype) + 0.5) / n
    error = target[:, None, :].detach() - pred[:, :, None]
    weight = (tau[None, :, None] - (error.detach() < 0).to(pred.dtype)).abs()
    huber = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none", beta=KAPPA)
    return (weight * huber).mean()


@torch.no_grad()
def targets(online, target, nxt, reward, done):
    # Select a single legal action by online mean, then gather its full target vector.
    # Terminal rows have only padding. They contribute immediate reward alone.
    scores = online(nxt).squeeze(-1).masked_fill(~legal_mask(nxt), -torch.inf)
    actions = scores.argmax(1)
    future = target.distribution(nxt)[torch.arange(len(nxt)), actions]
    return reward[:, None] + GAMMA * future.masked_fill(done[:, None], 0.0)


def make_q(method, teacher=None):
    """Construct a value model. A checkpoint restores the full model without a teacher."""
    if method not in RL_VARIANTS:
        raise ValueError(method)
    if teacher is not None and "warm_" not in method:
        raise ValueError("Only warm methods accept an imitation initializer")
    if method.startswith("gnn_"):
        from .gnn import GNNJointQ
        return GNNJointQ(1 if method.endswith("dqn") else QUANTILES, teacher)
    return JointQ(method, teacher)


class Learner:
    def __init__(self, method, teacher=None):
        if "warm_" in method and teacher is None:
            raise ValueError(f"{method} training requires an imitation model")
        self.online = make_q(method, teacher)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=3e-4)
        self.updates = 0

    def update(self, x, actions, nxt, reward, done):
        goal = targets(self.online, self.target, nxt, reward, done)
        predicted = self.online.distribution(x)[torch.arange(len(x)), actions]
        if self.online.count == 1:
            loss = F.smooth_l1_loss(predicted, goal, beta=KAPPA)
        else:
            loss = quantile_loss(predicted, goal)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0, error_if_nonfinite=True)
        self.opt.step()
        self.updates += 1
        if self.updates % 100 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()


def load_policy(method, seed, model_dir):
    saved = torch.load(Path(model_dir) / f"{method}_s{seed}.pt", map_location="cpu", weights_only=True)
    if (saved["method"], saved["seed"], saved["episodes"]) != (method, seed, 1536):
        raise ValueError("Incomplete or mismatched training run")
    policy = JointQ(method)
    policy.load_state_dict(saved["state"])
    return policy.eval()
