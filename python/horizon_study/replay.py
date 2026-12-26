"""Time-major n-step replay with optional proportional prioritization.

A simulator block is collected before indexing its trajectories. Reaching a
transition budget shortens the last spans without inventing terminal states.
The eventual capture label is shared only across rows of the same complete
trajectory, even when the outcome lies beyond a row's bootstrapping span.
"""
import numpy as np
import torch

from hybrid_study.model import HORIZON
from pursuit.rl import FEATURES
from pursuit.rl_train import N_STARTS


class Replay:
    def __init__(self, capacity=16384, *, nstep=1, priority=False):
        if capacity < 1 or not 1 <= nstep <= HORIZON:
            raise ValueError("Invalid replay capacity or n-step span")
        self.nstep = nstep
        self.priority = priority
        self.total = 0
        self.x = np.empty((capacity, 16, FEATURES), np.float32)
        self.action = np.empty(capacity, np.int64)
        self.nxt = np.empty_like(self.x)
        self.remaining = np.empty(capacity, np.int64)
        self.span = np.empty(capacity, np.int64)
        self.done = np.empty(capacity, bool)
        self.won = np.empty(capacity, bool)
        self.outcome = np.empty(capacity, np.float32)
        self.priorities = np.ones(capacity, np.float32)

    def insert_block(self, x, actions, nxt, slots, steps, done, won):
        """Convert one-step rows in time order, with slots local to this reset."""
        n = len(slots)
        if not n:
            return
        # Contiguous timesteps within each trajectory make lengths sufficient
        # for clipping spans, including a partial final vector of active starts.
        lengths = np.bincount(slots)
        lookup = np.empty((len(lengths), HORIZON), np.int64)
        lookup[slots, steps] = np.arange(n)
        outcome = np.full(len(lengths), -1., np.float32)
        outcome[slots[done]] = won[done]

        # A block larger than the ring still advances the cursor by its full size.
        keep = np.arange(max(0, n - len(self.x)), n)
        idx = (self.total + keep) % len(self.x)
        episode, t = slots[keep], steps[keep]
        span = np.minimum(self.nstep, lengths[episode] - t)
        last = lookup[episode, t + span - 1]
        self.x[idx] = x[keep]
        self.action[idx] = actions[keep]
        self.nxt[idx] = nxt[last]
        self.remaining[idx] = HORIZON - t
        self.span[idx] = span
        self.done[idx] = done[last]
        self.won[idx] = won[last]
        self.outcome[idx] = outcome[episode]
        self.priorities[idx] = 1.
        self.total += n

    def sample(self, rng, beta, size=128):
        n = min(self.total, len(self.x))
        if not n or size < 1:
            raise ValueError("Cannot sample an empty replay or batch")
        if self.priority:
            prob = (self.priorities[:n].astype(np.float64) + .001) ** .6
            prob /= prob.sum()
            idx = rng.choice(n, size=size, replace=True, p=prob)
            weight = (n * prob[idx]) ** (-beta)
            weights = torch.from_numpy((weight / weight.max()).astype(np.float32))
        else:
            idx = rng.integers(0, n, size=size)
            weights = torch.ones(size, dtype=torch.float32)
        fields = (self.x, self.action, self.nxt, self.remaining, self.span,
                  self.done, self.won, self.outcome)
        return idx, weights, tuple(torch.from_numpy(field[idx]) for field in fields)

    def update(self, idx, priorities):
        if not self.priority:
            return
        values = np.asarray(priorities, dtype=np.float32)
        if (values.shape != idx.shape or not np.isfinite(values).all() or (values < 0).any()
                or (idx < 0).any() or (idx >= min(self.total, len(self.x))).any()):
            raise ValueError("Invalid replay priority update")
        # Repeated draws of the same transition use the largest new TV error.
        self.priorities[idx] = 0.
        np.maximum.at(self.priorities, idx, values)


@torch.no_grad()
def collect(engine, graph, starts, model, replay, epsilon, rng, *, max_steps):
    """Collect at most max_steps actual transitions, preserving the Phase 2 RNG order."""
    active = engine.reset(starts)
    if len(active) != N_STARTS or not np.all(np.diff(active[:, 0]) > 0):
        raise ValueError("Wrong start count or order")
    initial_ids = active[:, 0].copy()
    limit = min(HORIZON * len(active), max_steps)
    features = np.empty((limit, 16, FEATURES), np.float32)
    successors = np.zeros_like(features)
    actions = np.empty(limit, np.int64)
    slots = np.empty(limit, np.int64)
    times = np.empty(limit, np.int64)
    done = np.ones(limit, bool)
    captured = np.zeros(limit, bool)
    x, legal = graph.encode(active[:, 1:])
    used = step = 0
    while len(active) and used < limit:
        left = limit - used
        if len(active) > left:
            engine.restrict_batch(left)
            active, x, legal = active[:left], x[:left], legal[:left]
        scores = model(torch.from_numpy(x), HORIZON - step).squeeze(-1).numpy().copy()
        explore = rng.random(len(x)) < epsilon
        random_scores = rng.random(legal.shape)
        scores[explore] = random_scores[explore]
        scores[~legal] = -np.inf
        moves = scores.argmax(1).astype(np.int32)

        rows = slice(used, used + len(active))
        features[rows] = x
        actions[rows] = moves
        times[rows] = step
        slots[rows] = np.searchsorted(initial_ids, active[:, 0])
        following, won, lost = engine.step(moves)
        if len(following) + len(won) + len(lost) != len(active):
            raise RuntimeError("Inconsistent terminal flags")
        if len(won):
            captured[used + np.searchsorted(active[:, 0], won)] = True
        if len(following):
            idx = used + np.searchsorted(active[:, 0], following[:, 0])
            x, legal = graph.encode(following[:, 1:])
            successors[idx] = x
            done[idx] = False
        used += len(active)
        active = following
        step += 1
    replay.insert_block(features[:used], actions[:used], successors[:used], slots[:used],
                        times[:used], done[:used], captured[:used])
    return int(captured[:used].sum())
