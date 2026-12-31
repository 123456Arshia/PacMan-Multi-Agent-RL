"""Train and evaluate the matched controls on one GPU, many models at a time.

Each network is tiny, so a GPU gains nothing from training one model after another.
Here all runs of one critic (four arms or more, ten seeds each) are stacked into a
single batched model, while fleet.hpp advances all of their episodes on CPU threads.
Every run keeps its own weights, optimizer state, replay, schedule, start files and
random streams, and draws from them in the same order as run.py. The two runners
differ only in floating-point rounding, which test_fleet.py measures.

  python3 -m controls_study.fleet --mode smoke      two batches per run, then a check
  python3 -m controls_study.fleet --mode train      140 runs, one critic at a time
  python3 -m controls_study.fleet --mode evaluate --suite published|controls|validation

Output has the layout of run.py and evaluate.py, so archive.py reads either. A finished
critic or evaluation task is skipped on restart.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, vmap
from torch.nn import functional as F

import _fleet
from flow_study.model import HIGH, LOW, FlowQ, integrate, matching_loss
from flow_study.run import ARCHIVE
from horizon_study.model import HorizonQ, _imitation, targets
from hybrid_study.model import HORIZON, HybridQ
from pursuit import phase2 as p
from pursuit.rl import GAMMA, legal_mask, quantile_loss
from . import evaluate as plays
from . import run as reference
from .learner import ARMS, network

STARTS = 32
CAPACITY = 16384
UPDATES = 40
MINIBATCH = 128
# Successors cut off by the transition budget are not replay rows. Keep the last eight
# batches of them, longer than any row of a 16,384-row ring survives.
KEPT = 8
FRAMES = CAPACITY + KEPT*STARTS + 1
ZERO = FRAMES - 1


# Stacked models.

def stack(models, device, grad=False):
    """One tensor per parameter with a leading model axis."""
    rows = [dict(m.named_parameters()) for m in models]
    return {k: torch.stack([r[k].detach() for r in rows]).to(device).requires_grad_(grad) for k in rows[0]}


def shell(model, device):
    """The module whose buffers and code are shared by all stacked weights."""
    return deepcopy(model).to(device).requires_grad_(False)


def pad(x, counts):
    """Packed rows in lane order to [lane, longest, ...], with zeros after each lane's rows."""
    counts = torch.as_tensor(counts, dtype=torch.long)
    width = int(counts.max())
    lane = torch.repeat_interleave(torch.arange(len(counts)), counts)
    first = torch.cumsum(counts, 0) - counts
    index = (lane*width + torch.arange(len(lane)) - first[lane]).to(x.device)
    out = x.new_zeros((len(counts)*width, *x.shape[1:]))
    out.index_copy_(0, index, x)
    return out.view(len(counts), width, *x.shape[1:]), index


class RunLoss(nn.Module):
    """The loss of learner.Agent for one run, with the teacher weight as an input."""

    def __init__(self, critic, online, target, teacher):
        super().__init__()
        self.critic = critic
        self.online, self.target, self.teacher = online, target, teacher

    def forward(self, weight, x, nxt, actions, remaining, span, done, won, phi, phi_next, source, times):
        rows = torch.arange(len(x), device=x.device)
        if self.critic == "hybrid":
            goal = targets(self.online, self.target, nxt, remaining, span, done, won)
            every = self.online.logits(x, remaining)
            logits = every[rows, actions]
            binary = F.binary_cross_entropy_with_logits(logits[:, 0], goal[:, 1:].sum(1), reduction="none")
            timing = -(goal[:, 1:] * F.log_softmax(logits[:, 1:], dim=1)).sum(1)
            loss = (binary + timing).mean()
            scores = self.online.expected(every).squeeze(-1)
        else:
            y = self.shaped(rows, nxt, span, done, won, phi, phi_next)
            if self.critic == "flow":
                coef = self.online.coefficients(x)
                loss = matching_loss(coef[rows, actions], y, source, times)
                scores = integrate(coef, self.online.base).mean(-1)
            else:
                z = self.online.distribution(x)
                loss = quantile_loss(z[rows, actions], y)
                scores = z.mean(-1)
        return loss + weight * _imitation(self.teacher, x, scores).mean()

    @torch.no_grad()
    def shaped(self, rows, nxt, span, done, won, phi, phi_next):
        """learner.shaped_targets without its type checks, which a stacked model fails."""
        scores = self.online(nxt).squeeze(-1).masked_fill(~legal_mask(nxt), -torch.inf)
        best = scores.argmax(1)
        flow = self.critic == "flow"
        if flow:
            future = integrate(self.target.coefficients(nxt)[rows, best], self.target.base)
        else:
            future = self.target.distribution(nxt)[rows, best]
        discount = GAMMA ** span.to(future.dtype)
        reward = discount / GAMMA * won.to(future.dtype) - phi
        reward = reward + (discount * phi_next).masked_fill(done, 0.)
        y = reward[:, None] + discount[:, None] * future.masked_fill(done[:, None], 0.)
        return torch.where(done[:, None], y, y.clamp(LOW, HIGH)) if flow else y


class Stack:
    """All runs of one critic: weights, targets, teachers and a joint Adam state."""

    def __init__(self, critic, runs, teachers, device):
        self.critic, self.runs, self.device = critic, runs, device
        self.arms = [ARMS[a] for a, _ in runs]
        online, self.noise = [], []
        for arm, seed in runs:
            # As in run.train_one: the seed covers the initial weights, then the flow noise.
            torch.manual_seed(seed)
            online.append(network(arm, teachers[seed]))
            generator = torch.Generator()
            generator.set_state(torch.get_rng_state())
            self.noise.append(generator)
        guides = [teachers[seed] for _, seed in runs]
        self.net = shell(online[0], device)
        self.loss_net = RunLoss(critic, shell(online[0], device), shell(online[0], device),
                                shell(guides[0], device))
        self.online = stack(online, device, grad=True)
        self.target = {k: v.detach().clone() for k, v in self.online.items()}
        self.teacher = stack(guides, device)
        self.weight = torch.tensor([.1*a.teacher for a in self.arms], device=device)
        self.opt = torch.optim.Adam(list(self.online.values()), lr=3e-4)
        self.updates = 0
        self.refresh = {k: torch.tensor([i for i, a in enumerate(self.arms) if a.refresh == k], device=device)
                        for k in sorted({a.refresh for a in self.arms})}
        self.act = vmap(lambda w, x: functional_call(self.net, w, (x,)).squeeze(-1))
        self.lossf = vmap(lambda online, target, teacher, *args: functional_call(self.loss_net, {
            **{f"online.{k}": v for k, v in online.items()},
            **{f"target.{k}": v for k, v in target.items()},
            **{f"teacher.{k}": v for k, v in teacher.items()}}, args))

    @torch.no_grad()
    def scores(self, x, counts):
        """Action values of packed rows, each scored by its own run's weights."""
        padded, index = pad(x, counts)
        return self.act(self.online, padded).flatten(0, 1)[index]

    def draw(self):
        """Source and time samples of the flow loss for one batch of updates."""
        if self.critic != "flow":
            blank = torch.zeros(UPDATES, len(self.runs), 1, device=self.device)
            return blank, blank
        pairs = [[(torch.randn(MINIBATCH, 16, generator=g)*.2, torch.rand(MINIBATCH, 16, generator=g))
                  for _ in range(UPDATES)] for g in self.noise]
        return tuple(torch.stack([torch.stack([u[k] for u in run]) for run in pairs], 1).to(self.device)
                     for k in (0, 1))

    def update(self, *batch):
        self.opt.zero_grad(set_to_none=True)
        losses = self.lossf(self.online, self.target, self.teacher, self.weight, *batch)
        losses.sum().backward()
        with torch.no_grad():
            grads = [v.grad for v in self.online.values()]
            norm = torch.stack([g.flatten(1).norm(dim=1) for g in grads]).norm(dim=0)
            scale = (5./(norm + 1e-6)).clamp(max=1.)
            for g in grads:
                g.mul_(scale.view(-1, *[1]*(g.dim()-1)))
        self.opt.step()
        self.updates += 1
        for every, rows in self.refresh.items():
            if self.updates % every == 0:
                for k, v in self.online.items():
                    self.target[k].index_copy_(0, rows, v.detach().index_select(0, rows))
        return losses.detach()

    def state(self, i):
        """The weights of one run as a state dict of learner.network."""
        base = self.net.state_dict()
        return {k: (self.online[k][i] if k in self.online else v).detach().cpu().clone() for k, v in base.items()}


# Replay with features on the GPU and bookkeeping on the CPU.

class Memory:
    """learner.Replay for many runs. A successor is stored as the index of its own row."""

    def __init__(self, runs, device):
        self.spans = [ARMS[a].span for a, _ in runs]
        n = len(runs)
        self.frames = torch.zeros((n*FRAMES, 16, 43), device=device)
        self.total = np.zeros(n, np.int64)
        shape = n, CAPACITY
        self.fields = dict(nxt=np.full(shape, ZERO), actions=np.zeros(shape, np.int64),
                           remaining=np.zeros(shape, np.int64), span=np.zeros(shape, np.int64),
                           done=np.zeros(shape, bool), won=np.zeros(shape, bool),
                           phi=np.zeros(shape, np.float32), phi_next=np.zeros(shape, np.float32))

    def insert(self, i, slots, steps, actions, following, done, won, phi, phi_next):
        """Index one finished block of run i, whose features are already in place."""
        n = len(slots)
        lengths = np.bincount(slots)
        lookup = np.empty((len(lengths), HORIZON), np.int64)
        lookup[slots, steps] = np.arange(n)
        span = np.minimum(self.spans[i], lengths[slots] - steps)
        last = lookup[slots, steps + span - 1]
        at = (self.total[i] + np.arange(n)) % CAPACITY
        for key, value in dict(nxt=following[last], actions=actions, remaining=HORIZON-steps, span=span,
                               done=done[last], won=won[last], phi=phi, phi_next=phi_next[last]).items():
            self.fields[key][i, at] = value
        self.total[i] += n

    def sample(self, streams, device):
        """All minibatches of one training batch, as [update, run, row] tensors."""
        size = np.minimum(self.total, CAPACITY)
        rows = np.stack([rng.integers(0, n, size=(UPDATES, MINIBATCH)) for rng, n in zip(streams, size)], 1)
        run = np.arange(len(size))[None, :, None]
        out = {k: torch.from_numpy(v[run, rows]).to(device) for k, v in self.fields.items()}
        base = torch.arange(len(size), device=device)[None, :, None]*FRAMES
        return torch.from_numpy(rows).to(device) + base, out.pop("nxt") + base, out


# Episodes.

class Host:
    """A reusable feature buffer that the simulator fills and the GPU copies from."""

    def __init__(self, device):
        self.device = device
        self.data = None

    def encode(self, fleet):
        n = fleet.rows
        if self.data is None or len(self.data) < n:
            self.data = torch.empty((max(4096, n), 16, 43), pin_memory=self.device.type == "cuda")
        phi = fleet.encode(self.data.numpy())
        return self.data[:n].to(self.device), phi


class Worlds:
    """Maps and their P5 tables, built ahead of use on spare threads."""

    def __init__(self, pool):
        self.pool, self.jobs = pool, {}

    def prefetch(self, mazes):
        for m in mazes:
            if m not in self.jobs:
                self.jobs[m] = self.pool.submit(_fleet.World, m)

    def __getitem__(self, maze):
        self.prefetch([maze])
        return self.jobs[maze].result()

    def drop(self, maze):
        self.jobs.pop(maze, None)


def collect(stack, memory, fleet, host, begin, epsilon, streams, target, batch):
    """Play until every run has `target` transitions. Mirrors learner.collect per run.

    begin(run, block) loads the next start file into the run's lane.
    """
    n = len(stack.runs)
    block, wins = np.zeros(n, np.int64), np.zeros(n, np.int64)
    used, step = np.zeros(n, np.int64), np.zeros(n, np.int64)
    size = HORIZON*STARTS
    log = dict(slots=np.empty((n, size), np.int64), steps=np.empty((n, size), np.int64),
               actions=np.empty((n, size), np.int64), following=np.empty((n, size), np.int64),
               done=np.empty((n, size), bool), won=np.empty((n, size), bool),
               phi=np.empty((n, size), np.float32), phi_next=np.empty((n, size), np.float32))
    before = np.full((n, STARTS), -1)
    cut, spilled = CAPACITY + (batch % KEPT)*STARTS, np.zeros(n, np.int64)

    def open_block(i):
        begin(i, block[i])
        block[i] += 1
        used[i] = step[i] = 0
        before[i] = -1

    def close_block(i):
        k = used[i]
        memory.insert(i, *(log[f][i, :k] for f in
                           ("slots", "steps", "actions", "following", "done", "won", "phi", "phi_next")))
        wins[i] += log["won"][i, :k].sum()
        used[i] = 0

    for i in range(n):
        open_block(i)
    while fleet.rows:
        counts, slots, _ = fleet.layout()
        x, phi = host.encode(fleet)
        lane = np.repeat(np.arange(n), counts)
        place = np.arange(len(lane)) - (np.cumsum(counts) - counts)[lane]
        left = np.minimum(target - memory.total - used, counts)
        playing = place < left[lane]
        at = used[lane] + place
        frame = np.where(playing, (memory.total[lane] + at) % CAPACITY, cut + spilled[lane] + place - left[lane])
        spilled += counts - left
        index = torch.from_numpy(lane*FRAMES + frame).to(stack.device)
        memory.frames.index_copy_(0, index, x)
        # These rows are the successors of the previous move of the same episodes.
        prior = before[lane, slots]
        linked = prior >= 0
        log["following"][lane[linked], prior[linked]] = frame[linked]
        log["phi_next"][lane[linked], prior[linked]] = phi[linked]
        moving = left.astype(np.int32)
        if not playing.all():
            fleet.restrict(moving)
            x = x[torch.from_numpy(playing).to(stack.device)]
            lane, slots, at, phi = lane[playing], slots[playing], at[playing], phi[playing]
        if len(lane):
            scores = stack.scores(x, moving).cpu().numpy().copy()
            legal = (x[:, :, 0] > 0).cpu().numpy()
            start = np.cumsum(moving) - moving
            for i in np.flatnonzero(moving):
                rows = slice(start[i], start[i]+moving[i])
                explore = streams[i].random(moving[i]) < epsilon
                noise = streams[i].random((moving[i], 16))
                scores[rows][explore] = noise[explore]
            scores[~legal] = -np.inf
            moves = scores.argmax(1).astype(np.int32)
            result = fleet.step(moves)
            for key, value in dict(slots=slots, steps=step[lane], actions=moves, following=ZERO,
                                   done=result != 0, won=result == 1, phi=phi, phi_next=0.).items():
                log[key][lane, at] = value
            before[lane, slots] = at
            used += moving
            step += moving > 0
        alive = fleet.layout()[0]
        for i in np.flatnonzero((alive == 0) & (used > 0)):
            close_block(i)
            if memory.total[i] < target:
                open_block(i)
    if (memory.total != target).any():
        raise RuntimeError("Interaction budget missed")
    return block, wins


def rollout(stack, fleet, host, world, starts, limit):
    """Greedy validation play of every run on one map. Return captures and moves per run."""
    n = len(stack.runs)
    for i in range(n):
        fleet.assign(i, world, starts, limit)
    wins, moves = np.zeros(n, np.int64), np.zeros(n, np.int64)
    while fleet.rows:
        counts = fleet.layout()[0]
        x, _ = host.encode(fleet)
        scores = stack.scores(x, counts).masked_fill(~legal_mask(x), -torch.inf)
        result = fleet.step(scores.argmax(1).to(torch.int32).cpu().numpy())
        lane = np.repeat(np.arange(n), counts)
        moves += counts
        wins += np.bincount(lane[result == 1], minlength=n)
    return wins, moves


# Training.

def train(critic, runs, teachers, out, device, threads, batches=reference.BATCHES,
          snapshots=None, every=reference.EVERY, validate=True, say=print):
    """Train all runs of one critic in step. Return logs, curves and snapshots per run."""
    snapshots = snapshots or (reference.PUBLISHED, batches)
    stack_, memory = Stack(critic, runs, teachers, device), Memory(runs, device)
    host, n = Host(device), len(runs)
    seeds = sorted({s for _, s in runs})
    plan = {s: reference.schedule(s)[:batches] for s in seeds}
    samples = [np.random.default_rng([s, 712]) for _, s in runs]
    logs, curves, states = [[] for _ in runs], [[] for _ in runs], [{} for _ in runs]
    begin = monotonic()
    with ThreadPoolExecutor(threads) as pool:
        worlds = Worlds(pool)
        validation = p.data.layouts("val") if validate else []
        worlds.prefetch([m for m, _ in validation])
        worlds.prefetch(dict.fromkeys(m for s in seeds for m in plan[s]))
        tests = [(m, worlds[m], worlds[m].starts(f)) for m, f in validation]
        fleet, checks = _fleet.Fleet(n, threads), _fleet.Fleet(n, threads)
        files = {}

        def starts(seed, i, block):
            """Parsed start file, made once and shared by all arms of the seed."""
            def make():
                maze = plan[seed][i]
                return worlds[maze].starts(reference.start_file(out, maze, seed, i, block))
            key = seed, i, block
            if key not in files:
                files[key] = pool.submit(make)
            return files[key]

        def check(done):
            for maze, world, first in tests:
                wins, moves = rollout(stack_, checks, host, world, first, reference.VAL_STARTS)
                for i, (arm, seed) in enumerate(runs):
                    curves[i].append(dict(seed=seed, arm=arm, batches=done, map=maze.stem,
                                          episodes=reference.VAL_STARTS, captures=int(wins[i]), steps=int(moves[i])))
            if tests:
                rate = np.mean([r["captures"]/r["episodes"] for c in curves for r in c[-len(tests):]])
                spent = monotonic()-begin
                rest = f", about {spent*(batches-done)/done/60:.0f} min left" if done else ""
                say(f"{critic}: batch {done}/{batches}, mean validation capture {rate:.1%}, "
                    f"{spent/60:.1f} min{rest}", flush=True)

        for m in {m for s in seeds for m in plan[s]}:
            worlds[m]
        check(0)
        for i in range(batches):
            for s in seeds:
                for j, blocks in ((i, 3), (i+1, 2)):
                    for b in range(blocks if j < batches else 0):
                        starts(s, j, b)
            streams = [np.random.default_rng([s, i, 151]) for _, s in runs]
            block, wins = collect(
                stack_, memory, fleet, host,
                lambda r, b: fleet.assign(r, worlds[plan[runs[r][1]][i]], starts(runs[r][1], i, b).result()),
                reference.epsilon(i), streams, (i+1)*p.TRANSITIONS, i)
            x, nxt, batch = memory.sample(samples, device)
            source, times = stack_.draw()
            losses = []
            for u in range(UPDATES):
                rows = {k: v[u] for k, v in batch.items()}
                shape = n, MINIBATCH, 16, 43
                losses.append(stack_.update(
                    memory.frames[x[u].flatten()].view(shape), memory.frames[nxt[u].flatten()].view(shape),
                    rows["actions"], rows["remaining"], rows["span"], rows["done"], rows["won"],
                    rows["phi"], rows["phi_next"], source[u], times[u]))
            loss = torch.stack(losses).mean(0).cpu().numpy()
            if not np.isfinite(loss).all():
                raise ArithmeticError(f"Nonfinite loss in batch {i}")
            for r, (arm, seed) in enumerate(runs):
                logs[r].append(dict(seed=seed, arm=arm, batch=i, map=plan[seed][i].stem,
                                    epsilon=reference.epsilon(i), blocks=int(block[r]), captures=int(wins[r]),
                                    transitions=p.TRANSITIONS, updates=UPDATES, loss=float(loss[r])))
            for key in [k for k in files if k[1] <= i]:
                files.pop(key).cancel()
            if (i+1) % every == 0 or i+1 == batches:
                check(i+1)
            if i+1 in snapshots:
                for r in range(n):
                    states[r][i+1] = stack_.state(r)
    return logs, curves, states


def describe(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    return "Apple GPU" if device.type == "mps" else "CPU"


def signature(seeds, batches, device):
    """The inputs of run.py plus the files of this runner and the GPU it uses."""
    info = reference.signature(seeds, batches)
    files = [p.ROOT/"python/controls_study"/n for n in
             ("fleet.py", "fleet.hpp", "features.hpp", "_fleet.pyx", "evaluate.py", "_arena.pyx")]
    files.append(p.ROOT/"results/controls/DEVIATIONS.md")
    info["source"].update({str(f.relative_to(p.ROOT)): p.digest(f) for f in files})
    info.update(runner="controls_study.fleet", device=device.type, accelerator=describe(device),
                cuda=torch.version.cuda, cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    return info


def train_all(out, seeds, batches, device, threads):
    for part in ("models", "train", "curves", "starts"):
        (out/part).mkdir(parents=True, exist_ok=True)
    path, info = out/"run.json", signature(seeds, batches, device)
    if path.exists() and json.loads(path.read_text()) != info:
        old = json.loads(path.read_text())
        changed = {k: (old.get(k), info[k]) for k in info if k != "source" and old.get(k) != info[k]}
        raise ValueError(f"This folder holds a run with other inputs: {changed or 'changed source files'}. Restart "
                         f"with the same GPU type and software, or delete {out} to begin again.")
    p.write_json(path, info)
    teachers = {s: p.read_model(ARCHIVE, s, "gnn_il") for s in seeds}
    for critic in ("hybrid", "qr", "flow"):
        runs = [(a, s) for a in ARMS if ARMS[a].critic == critic for s in seeds]
        if all((out/"models"/f"{a}_s{s}.pt").exists() for a, s in runs):
            print(f"{critic}: already trained", flush=True)
            continue
        results = train(critic, runs, teachers, out, device, threads, batches,
                        snapshots=(min(reference.PUBLISHED, batches), batches))
        for (arm, seed), log, curve, states in zip(runs, *results):
            p.write_csv(out/"train"/f"{arm}_s{seed}.csv", log)
            p.write_csv(out/"curves"/f"{arm}_s{seed}.csv", curve)
            target = out/"models"/f"{arm}_s{seed}.pt"
            torch.save(dict(seed=seed, arm=arm, states=states), target.with_suffix(".tmp"))
            target.with_suffix(".tmp").replace(target)
        print(f"{critic}: saved {len(runs)} runs", flush=True)
    print("Frozen", len(seeds)*len(ARMS), "runs", reference.freeze(out, seeds, batches), flush=True)


# Evaluation.

class Panel:
    """Frozen models of one architecture, stacked."""

    def __init__(self, names, device):
        models = [plays.model(n) for n in names]
        self.names, self.first = names, models[0]
        self.hybrid = isinstance(self.first, HybridQ)
        self.clocked = isinstance(self.first, HorizonQ)
        self.net, self.weights = shell(self.first, device), stack(models, device)
        extra = (None,) if self.clocked else ()
        self.act = vmap(lambda w, x, *left: functional_call(self.net, w, (x, *left)).squeeze(-1),
                        in_dims=(0, 0, *extra))
        if self.hybrid:
            wrapped = Forecast(self.net)
            self.law = vmap(lambda w, x, *left: functional_call(
                wrapped, {f"net.{k}": v for k, v in w.items()}, (x, *left)), in_dims=(0, 0, *extra))

    @staticmethod
    def key(name):
        model = plays.model(name)
        return (type(model).__name__, getattr(model, "clock", None), getattr(model, "mask", None),
                tuple((k, tuple(v.shape)) for k, v in model.named_parameters()))


class Forecast(nn.Module):
    """Capture probability of every joint move."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, *left):
        return self.net.distribution(x, *left)[..., 1:].sum(-1)


def panels(names, device):
    groups = defaultdict(list)
    for n in names:
        groups[Panel.key(n)].append(n)
    return [Panel(g, device) for g in groups.values()]


class Visits:
    """The repeat penalty of pursuit.policy.Controller for the lanes that use it."""

    def __init__(self, lanes):
        self.lanes, self.counts = lanes, {}

    def adjust(self, scores, lane, slots, cells):
        """Lower the score of moves already tried in the same position of an episode."""
        self.rows = [r for r in np.flatnonzero(np.isin(lane, self.lanes))]
        self.seen = [self.counts.setdefault((lane[r], slots[r], *cells[r]), np.zeros(16, np.uint8))
                     for r in self.rows]
        for r, c in zip(self.rows, self.seen):
            scores[r] -= np.float32(p.PENALTY)*c

    def record(self, moves):
        for r, c in zip(self.rows, self.seen):
            c[moves[r]] += 1


@torch.inference_mode()
def play(stacks, names, world, starts, count, evader, fleet, host):
    """Return steps, captured and first-move capture forecast as [model, start], plus G4."""
    order = [n for s in stacks for n in s.names]
    n = len(order)
    for i in range(n):
        fleet.assign(i, world, starts, count, evader)
    fleet.assign(n, world, starts, count, evader, scripted=True)
    steps, won = np.zeros((n+1, count), np.uint8), np.zeros((n+1, count), bool)
    forecast = np.full((n, count), np.nan, np.float32)
    visits = Visits([i for i, name in enumerate(order) if name.startswith("teacher/repeat/")])
    for t in range(HORIZON):
        counts, slots, cells = fleet.layout()
        lane = np.repeat(np.arange(n+1), counts)
        x, _ = host.encode(fleet)
        scores = torch.full((len(lane), 16), -torch.inf, device=x.device)
        row = first = 0
        for s in stacks:
            mine = counts[first:first+len(s.names)]
            rows = slice(row, row+int(mine.sum()))
            if mine.sum():
                padded, index = pad(x[rows], mine)
                left = (torch.full((padded.shape[1],), HORIZON-t, device=x.device),) if s.clocked else ()
                scores[rows] = s.act(s.weights, padded, *left).flatten(0, 1)[index]
                if t == 0 and s.hybrid:
                    law = s.law(s.weights, padded, *left).flatten(0, 1)[index]
                    best = scores[rows].masked_fill(~legal_mask(x[rows]), -torch.inf).argmax(1, keepdim=True)
                    forecast[lane[rows], slots[rows]] = law.gather(1, best).squeeze(1).cpu().numpy()
            row, first = rows.stop, first+len(s.names)
        values = scores.masked_fill(~legal_mask(x), -torch.inf).cpu().numpy()
        visits.adjust(values, lane, slots, cells)
        moves = values.argmax(1).astype(np.int32)
        visits.record(moves)
        steps[lane, slots] += 1
        result = fleet.step(moves)
        won[lane[result == 1], slots[result == 1]] = True
        if not fleet.rows:
            back = np.argsort([names.index(m) for m in order])
            return steps[back], won[back], forecast[back], won[n]
    raise RuntimeError("Episodes did not end at the horizon")


def evaluate(suite, device, threads, only=None):
    """Play one suite. Tasks on the same map run together so its P5 table is built once."""
    (plays.OUT/"eval").mkdir(parents=True, exist_ok=True)
    tasks = [t for t in plays.tasks(suite) if not plays.shard(*t).exists()]
    if only:
        tasks = [t for t in tasks if only in plays.shard(*t).name]
    order = {m: i for i, m in enumerate(dict.fromkeys(t[2] for t in tasks))}
    tasks.sort(key=lambda t: order[t[2]])
    mazes, host, begin, ready = list(order), Host(device), monotonic(), {}
    with ThreadPoolExecutor(threads) as pool:
        worlds = Worlds(pool)
        for i, task in enumerate(tasks):
            _, split, maze, file, count, evader = task
            now = mazes.index(maze)
            for old in mazes[:now]:
                worlds.drop(old)
            worlds.prefetch(mazes[now:now+max(2, threads)])
            names = plays.roster(suite, evader)
            key = tuple(names)
            if key not in ready:
                ready[key] = panels(names, device), _fleet.Fleet(len(names)+1, threads)
            stacks, fleet = ready[key]
            world = worlds[maze]
            steps, won, forecast, g4 = play(stacks, names, world, world.starts(file), count, evader, fleet, host)
            plays.save(task, names, steps, won, forecast, g4)
            spent = monotonic()-begin
            print(f"[{i+1}/{len(tasks)}] {plays.shard(*task).stem}: {won.mean():.1%} mean, G4 {g4.mean():.1%}, "
                  f"about {spent*(len(tasks)-i-1)/(i+1)/60:.0f} min left", flush=True)
    print(f"{suite}: complete", flush=True)


def pick(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    # Prefer deterministic kernels, and only warn where a stacked operation has none.
    torch.use_deterministic_algorithms(True, warn_only=True)
    return device


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--mode", choices=("smoke", "train", "evaluate"), required=True)
    cli.add_argument("--suite", choices=("published", "controls", "validation"))
    cli.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    cli.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0))
                     if hasattr(os, "sched_getaffinity") else os.cpu_count())
    cli.add_argument("--only", help="Evaluate only tasks whose name contains this text")
    args = cli.parse_args()
    device = pick(args.device)
    print(f"{args.mode} on {describe(device)}, {args.threads} simulator threads, PyTorch {torch.__version__}", flush=True)
    if args.mode == "evaluate":
        if not args.suite:
            cli.error("--mode evaluate needs --suite")
        evaluate(args.suite, device, args.threads, args.only)
    elif args.mode == "smoke":
        train_all(reference.OUT.with_name("controls_smoke"), (0, 1), 2, device, args.threads)
    else:
        train_all(reference.OUT, p.SEEDS, reference.BATCHES, device, args.threads)


if __name__ == "__main__":
    main()
