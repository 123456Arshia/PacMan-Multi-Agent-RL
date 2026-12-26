"""Conditional flow matching for a discounted, shaped, scalar team return.

The GNN generates a time-dependent velocity field for each legal move pair.
Its 16 outputs are velocities at the vertices of a 2 x 8 grid in (time, return).
They are NOT 16 quantiles. Integrating the vector field transports base noise
to return samples. Every joint decision uses the resulting mean.
"""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from pursuit.gnn import GNNJointQ
from pursuit.rl import GAMMA, legal_mask

POLICIES = ("gnn_flow", "gnn_warm_flow")
BASE_SD = .20
PARTICLES = 16
STEPS = 4
LOW, HIGH = -.75, 1.
KNOTS = 8


def velocity(coef, z, t):
    """Bilinear interpolation, constant in z outside the knots, continuous at knots.

    coef [...,16], z [...,samples], t scalar or broadcastable to z.
    """
    grid = ((z - LOW) * ((KNOTS - 1)/(HIGH - LOW))).clamp(0., KNOTS-1)
    left = grid.long().clamp_max(KNOTS-2)
    frac = grid - left
    if isinstance(t, (int, float)):
        # In the ODE all particles share one evaluation time.
        values = torch.lerp(coef[..., :KNOTS], coef[..., KNOTS:], t)
        return torch.lerp(values.gather(-1, left), values.gather(-1, left+1), frac)
    v0 = torch.lerp(coef.gather(-1, left), coef.gather(-1, left+1), frac)
    v1 = torch.lerp(coef.gather(-1, left+KNOTS), coef.gather(-1, left+KNOTS+1), frac)
    return torch.lerp(v0, v1, t)


def integrate(coef, base, steps=STEPS):
    """Heun predictor-corrector, integrating dx/dt from 0 to 1."""
    if steps < 1:
        raise ValueError("Positive integration step count required")
    z = base.expand(*coef.shape[:-1], base.shape[-1])
    h = 1. / steps
    for k in range(steps):
        v = velocity(coef, z, k*h)
        end = velocity(coef, z+h*v, (k+1)*h)
        z = z + (.5*h)*(v+end)
    return z


class FlowQ(nn.Module):
    """Graph-conditioned velocity field using the Phase 2 dueling backbone."""

    def __init__(self, teacher=None):
        super().__init__()
        # All knots start with identical velocity. The initial transport is a
        # translation, preserving the teacher's initial greedy action ordering.
        self.field = GNNJointQ(count=2*KNOTS, teacher=teacher)
        p = (torch.arange(PARTICLES, dtype=torch.float64)+.5)/PARTICLES
        self.register_buffer("base", (BASE_SD * torch.special.ndtri(p)).float())

    def coefficients(self, x):
        return self.field.distribution(x)

    def distribution(self, x):
        return integrate(self.coefficients(x), self.base)

    def forward(self, x):
        return self.distribution(x).mean(-1, keepdim=True)


@torch.no_grad()
def bellman_samples(online, target, nxt, rewards, done):
    """Double selection on integrated online means, frozen target flow for evaluation."""
    legal = legal_mask(nxt)
    if ((~done) & ~legal.any(1)).any():
        raise ValueError("Missing legal action for a continuing transition")
    scores = online(nxt).squeeze(-1).masked_fill(~legal, -torch.inf)
    actions = scores.argmax(1)
    coeff = target.coefficients(nxt)[torch.arange(len(nxt), device=nxt.device), actions]
    future = integrate(coeff, target.base)
    y = rewards[:, None] + GAMMA * future.masked_fill(done[:, None], 0.)
    # True shaped returns lie in [-.75,1] because potential is in [0,.75].
    # Project only bootstrapped targets. Terminal rewards are passed through exactly.
    return torch.where(done[:, None], rewards[:, None], y.clamp(LOW, HIGH))


def matching_loss(coef, endpoints, source=None, times=None):
    """Independent Gaussian-to-Bellman pairs on a straight conditional path."""
    y = endpoints.detach()
    if source is None:
        source = torch.randn_like(y)*BASE_SD
    if times is None:
        times = torch.rand_like(y)
    z = torch.lerp(source, y, times)
    return F.mse_loss(velocity(coef, z, times), y-source)


class FlowLearner:
    def __init__(self, name, teacher=None):
        if name not in POLICIES or (name == "gnn_warm_flow") != (teacher is not None):
            raise ValueError("Only gnn_warm_flow requires an imitation teacher")
        self.online = FlowQ(teacher)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=.0003)
        self.updates = 0

    def update(self, x, actions, nxt, reward, done):
        y = bellman_samples(self.online, self.target, nxt, reward, done)
        selected = self.online.coefficients(x)[torch.arange(len(x), device=x.device), actions]
        loss = matching_loss(selected, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5., error_if_nonfinite=True)
        self.opt.step()
        self.updates += 1
        if self.updates % 100 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.item()
