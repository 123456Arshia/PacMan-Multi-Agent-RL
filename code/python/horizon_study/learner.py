"""Matched imitation initialization, hybrid ablations and two unchanged controls."""
from copy import deepcopy

import torch
from torch import nn

from hybrid_study import learner as previous
from pursuit import phase2 as p
from .model import HorizonQ, objective
from . import replay as transitions

# A single source of truth for the model, collector and loss.
OPTIONS = {
    "base": (),
    "clock": ("clock",),
    "nstep": ("nstep",),
    "imitate": ("imitate",),
    "priority": ("priority",),
    "calibrate": ("calibrate",),
    "mask": ("mask",),
    "clock_il": ("clock", "imitate"),
    "horizon_il": ("clock", "mask", "imitate"),
    "full": ("clock", "nstep", "imitate", "priority", "calibrate", "mask"),
}
CONTROLS = {"qr": previous.QR, "flow": previous.FLOW}
POLICIES = (*OPTIONS, *CONTROLS)
UPDATES = p.TRANSITIONS * p.BATCHES // 64


def network(policy, teacher=None):
    if policy in CONTROLS:
        return previous.network(CONTROLS[policy], teacher)
    flags = OPTIONS[policy]
    return HorizonQ(teacher, clock="clock" in flags, mask="mask" in flags)


def clock_tensor(x, remaining):
    return torch.full((len(x),), remaining, dtype=torch.long, device=x.device)


class Inference(previous.Inference):
    remaining = 100

    @torch.no_grad()
    def __call__(self, x, remaining=None):
        x = x.to(self.device)
        left = self.remaining if remaining is None else remaining
        if isinstance(self.model, HorizonQ):
            return self.model(x, clock_tensor(x, left)).cpu()
        return self.model(x).cpu()

    @torch.no_grad()
    def forecast(self, x):
        x = x.to(self.device)
        if isinstance(self.model, HorizonQ):
            return self.model.distribution(x, clock_tensor(x, self.remaining))
        return self.model.distribution(x)


class HybridAgent(previous.Agent):
    def __init__(self, policy, teacher, device):
        if teacher is None:
            raise ValueError("Missing imitation initialization")
        self.device = torch.device(device)
        self.flags = OPTIONS[policy]
        self.online = network(policy, teacher).to(self.device)
        self.target = deepcopy(self.online).eval().requires_grad_(False)
        self.teacher = None
        if "imitate" in self.flags:
            self.teacher = deepcopy(teacher).eval().requires_grad_(False).to(self.device)
        self.opt = torch.optim.Adam(self.online.parameters(), lr=3e-4)
        self.updates = 0

    def update(self, replay, rng):
        beta = .4 + .6 * self.updates / (UPDATES - 1)
        idx, weights, batch = replay.sample(rng, beta)
        self.opt.zero_grad(set_to_none=True)
        losses, tv = objective(self.online, self.target, self.teacher,
                               *(t.to(self.device) for t in batch),
                               imitate="imitate" in self.flags, calibrate="calibrate" in self.flags)
        loss = (losses * weights.to(self.device)).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5., error_if_nonfinite=True)
        self.opt.step()
        if "priority" in self.flags:
            replay.update(idx, tv.cpu().numpy())
        self.updates += 1
        if self.updates % 100 == 0:
            self.target.load_state_dict(self.online.state_dict())
        return loss.detach()


class ControlAgent(previous.Agent):
    def update(self, replay, rng):
        return super().update(replay.sample(rng))


def components(policy, teacher, device, capacity):
    if policy in CONTROLS:
        return ControlAgent(CONTROLS[policy], teacher, device), p.Replay(capacity), p.collect
    flags = OPTIONS[policy]
    memory = transitions.Replay(capacity, nstep=5 if "nstep" in flags else 1,
                                priority="priority" in flags)
    return HybridAgent(policy, teacher, device), memory, transitions.collect
