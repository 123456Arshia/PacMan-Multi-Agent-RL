"""Three critics crossed with two interventions, under one collector and one replay.

The horizon study gave the teacher penalty and five-step targets to the hybrid only.
Here the hybrid, QR-DQN and flow critics each get all four combinations, so a gain
can be attributed to the intervention or to the critic. Two more hybrid arms refresh
the target network ten times as often, to test how much of the five-step gain comes
from slow propagation of terminal outcomes under one-step targets.

QR-DQN and flow keep their original potential shaping. Over a span of m moves the
shaped return telescopes to 0.99^(m-1) * captured - phi(first) + 0.99^m * phi(last),
with phi(last) = 0 at termination. For m = 1 this is the original reward.
"""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from flow_study.model import FlowQ, HIGH, LOW, integrate, matching_loss
from horizon_study.model import HorizonQ, _imitation, objective
from horizon_study import replay as horizon
from hybrid_study.model import HORIZON
from pursuit.gnn import GNNJointQ
from pursuit.rl import FEATURES, GAMMA, legal_mask, quantile_loss
from pursuit.rl_train import N_STARTS, potential


@dataclass(frozen=True)
class Arm:
    critic: str
    span: int = 1
    teacher: bool = False
    refresh: int = 100


ARMS = {}
for _critic in ("hybrid", "qr", "flow"):
    ARMS[_critic] = Arm(_critic)
    ARMS[_critic + "_n5"] = Arm(_critic, span=5)
    ARMS[_critic + "_kl"] = Arm(_critic, teacher=True)
    ARMS[_critic + "_n5_kl"] = Arm(_critic, span=5, teacher=True)
ARMS["hybrid_fast"] = Arm("hybrid", refresh=10)
ARMS["hybrid_n5_fast"] = Arm("hybrid", span=5, refresh=10)


class Unclocked(HorizonQ):
    """The original hybrid. Accept and ignore the clock so all critics share one call."""

    def forward(self, x, remaining=None):
        return self.expected(self.logits(x, remaining))

    def distribution(self, x, remaining=None):
        return super().distribution(x, remaining)


def network(arm, teacher=None):
    critic = ARMS[arm].critic if isinstance(arm, str) else arm.critic
    return {"hybrid": Unclocked, "qr": lambda t: GNNJointQ(16, t), "flow": FlowQ}[critic](teacher)


class Replay(horizon.Replay):
    """Uniform horizon replay that also keeps the potential at both ends of each span."""

    def __init__(self, capacity=16384, *, nstep=1):
        super().__init__(capacity, nstep=nstep)
        self.phi = np.zeros(capacity, np.float32)
        self.phi_next = np.zeros(capacity, np.float32)

    def insert(self, x, actions, nxt, slots, steps, done, won, phi, phi_next):
        n = len(slots)
        before = self.total
        self.insert_block(x, actions, nxt, slots, steps, done, won)
        if not n:
            return
        # Same row selection as insert_block, which stores each span's last successor.
        lookup = np.empty((slots.max() + 1, HORIZON), np.int64)
        lookup[slots, steps] = np.arange(n)
        keep = np.arange(max(0, n - len(self.x)), n)
        idx = (before + keep) % len(self.x)
        last = lookup[slots[keep], steps[keep] + self.span[idx] - 1]
        self.phi[idx] = phi[keep]
        self.phi_next[idx] = phi_next[last]

    def sample(self, rng, size=128):
        idx, _, batch = super().sample(rng, 1., size)
        extra = tuple(torch.from_numpy(a[idx]) for a in (self.phi, self.phi_next))
        return batch + extra


@torch.no_grad()
def collect(engine, graph, starts, model, replay, epsilon, rng, *, max_steps):
    """The horizon collector, with the potential recorded. Same order of random draws."""
    active = engine.reset(starts)
    if len(active) != N_STARTS or not np.all(np.diff(active[:, 0]) > 0):
        raise ValueError("Wrong start count or order")
    ids = active[:, 0].copy()
    limit = min(HORIZON * len(active), max_steps)
    features = np.empty((limit, 16, FEATURES), np.float32)
    successors = np.zeros_like(features)
    actions, slots, times = (np.empty(limit, np.int64) for _ in range(3))
    done = np.ones(limit, bool)
    captured = np.zeros(limit, bool)
    phi = np.zeros(limit, np.float32)
    phi_next = np.zeros(limit, np.float32)
    x, legal = graph.encode(active[:, 1:])
    value = potential(graph, active[:, 1:])
    used = step = 0
    while len(active) and used < limit:
        left = limit - used
        if len(active) > left:
            engine.restrict_batch(left)
            active, x, legal, value = active[:left], x[:left], legal[:left], value[:left]
        scores = model(torch.from_numpy(x)).squeeze(-1).numpy().copy()
        explore = rng.random(len(x)) < epsilon
        random_scores = rng.random(legal.shape)
        scores[explore] = random_scores[explore]
        scores[~legal] = -np.inf
        moves = scores.argmax(1).astype(np.int32)
        rows = slice(used, used + len(active))
        features[rows], actions[rows], times[rows], phi[rows] = x, moves, step, value
        slots[rows] = np.searchsorted(ids, active[:, 0])
        following, won, lost = engine.step(moves)
        if len(following) + len(won) + len(lost) != len(active):
            raise RuntimeError("Inconsistent terminal flags")
        if len(won):
            captured[used + np.searchsorted(active[:, 0], won)] = True
        if len(following):
            idx = used + np.searchsorted(active[:, 0], following[:, 0])
            x, legal = graph.encode(following[:, 1:])
            value = potential(graph, following[:, 1:])
            successors[idx], done[idx], phi_next[idx] = x, False, value
        used += len(active)
        active = following
        step += 1
    replay.insert(features[:used], actions[:used], successors[:used], slots[:used],
                  times[:used], done[:used], captured[:used], phi[:used], phi_next[:used])
    return int(captured[:used].sum())


@torch.no_grad()
def shaped_targets(online, target, nxt, span, done, won, phi, phi_next):
    """Particles of the shaped span return, with Double DQN selection."""
    rows = torch.arange(len(nxt), device=nxt.device)
    scores = online(nxt).squeeze(-1).masked_fill(~legal_mask(nxt), -torch.inf)
    best = scores.argmax(1)
    if isinstance(target, FlowQ):
        future = integrate(target.coefficients(nxt)[rows, best], target.base)
    else:
        future = target.distribution(nxt)[rows, best]
    discount = GAMMA ** span.to(future.dtype)
    reward = discount / GAMMA * won.to(future.dtype) - phi
    reward = reward + (discount * phi_next).masked_fill(done, 0.)
    y = reward[:, None] + discount[:, None] * future.masked_fill(done[:, None], 0.)
    if isinstance(target, FlowQ):
        y = torch.where(done[:, None], y, y.clamp(LOW, HIGH))
    return y


class Agent:
    def __init__(self, arm, teacher, *, lr=3e-4):
        self.arm = ARMS[arm]
        self.online = network(arm, teacher)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.teacher = (deepcopy(teacher).eval().requires_grad_(False)
                        if self.arm.teacher else None)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.updates = 0

    def loss(self, x, actions, nxt, remaining, span, done, won, outcome, phi, phi_next):
        if self.arm.critic == "hybrid":
            losses, _ = objective(self.online, self.target, self.teacher, x, actions, nxt,
                                  remaining, span, done, won, outcome, imitate=self.arm.teacher)
            return losses.mean()
        y = shaped_targets(self.online, self.target, nxt, span, done, won, phi, phi_next)
        rows = torch.arange(len(x))
        if self.arm.critic == "flow":
            coef = self.online.coefficients(x)
            loss = matching_loss(coef[rows, actions], y)
            scores = integrate(coef, self.online.base).mean(-1) if self.teacher else None
        else:
            z = self.online.distribution(x)
            loss = quantile_loss(z[rows, actions], y)
            scores = z.mean(-1)
        if self.teacher is not None:
            # The potential depends on the state alone, so it cancels in the softmax.
            loss = loss + .1 * _imitation(self.teacher, x, scores).mean()
        return loss

    def update(self, batch):
        self.opt.zero_grad(set_to_none=True)
        loss = self.loss(*batch)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5., error_if_nonfinite=True)
        self.opt.step()
        self.updates += 1
        if self.updates % self.arm.refresh == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.detach()
