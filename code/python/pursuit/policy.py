"""A joint policy. Only graph distances, edges and observed positions enter inference."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

JOINT = np.arange(16)
PENALTY = 2.0


@dataclass
class Graph:
    neighbors: np.ndarray
    distance: np.ndarray

    def __post_init__(self):
        self.degree = (self.neighbors >= 0).sum(1)
        self.junctions = self.degree >= 3
        # Illegal evader options are padded with STAY. The mask counts STAY only once.
        cells = np.arange(len(self.neighbors))[:, None]
        self.options = np.column_stack((self.neighbors, cells))
        self.present = self.options >= 0
        self.options = np.where(self.present, self.options, cells)

    def encode(self, positions):
        """Return [batch,16,features] and [batch,16] legal mask. j = a0 + 4*a1."""
        p, a, b = positions.T
        x = self.neighbors[a][:, JOINT % 4]
        y = self.neighbors[b][:, JOINT // 4]
        legal = (x >= 0) & (y >= 0)
        i, j = np.nonzero(legal)
        f = self._features(p[i], a[i], b[i], x[i, j], y[i, j])
        out = np.zeros((*legal.shape, f.shape[1]), dtype=np.float32)
        out[i, j] = f
        return out, legal

    def _features(self, p, a, b, x, y):
        d, deg = self.distance, self.degree
        da, db, dx, dy = d[p, a], d[p, b], d[p, x], d[p, y]
        near, far = np.minimum(da, db), np.maximum(da, db)
        post_near, post_far = np.minimum(dx, dy), np.maximum(dx, dy)
        separation, post_sep = d[a, b], d[x, y]
        # Sort paired measurements, without assigning permanent roles to ghost slots.
        features = [
            near/10, far/20, post_near/10, post_far/20, post_near-near, post_far-far,
            near == 1, near == 2, post_near == 0, post_near == 1, post_far <= 2,
            separation/20, post_sep/20, post_sep-separation, x == y, (x == b) & (y == a),
            (da+db-separation)/20, (dx+dy-post_sep)/20, dx+dy == post_sep,
            deg[p]/4, np.minimum(deg[x], deg[y])/4, np.maximum(deg[x], deg[y])/4,
        ]

        # Areas defined relative to the current evader position. These are geometry
        # features, not a prediction of the actual response or an oracle query.
        dp = d[p]
        before = np.minimum(d[a], d[b]) - dp
        margin = np.minimum(d[x], d[y]) - dp
        safe = margin > 0
        size = safe.sum(1)
        diff = size - (before > 0).sum(1)
        junctions = (safe & self.junctions).sum(1)
        features.extend([
            size/len(deg), np.log1p(size)/4, np.arcsinh(diff)/3,
            np.arcsinh((margin >= 0).sum(1) - (before >= 0).sum(1))/3,
            np.log1p(junctions)/4, np.max(dp * safe, axis=1)/20,
            np.log1p((safe & (dp <= 4)).sum(1))/3,
            np.log1p((margin == 0).sum(1))/4,
            np.log1p((margin >= 2).sum(1))/4,
            np.log1p((margin.clip(min=0)).sum(1))/6,
        ])

        # Cover all possible simultaneous responses, including edge swaps.
        o, mask = self.options[p], self.present[p]
        u, v = d[x[:, None], o], d[y[:, None], o]
        gap = np.minimum(u, v)
        swap = ((x == p)[:, None] & (o == a[:, None])) | ((y == p)[:, None] & (o == b[:, None]))
        gap[swap] = 0
        count = mask.sum(1)
        escape = gap.max(1)
        features.extend([
            escape/10, escape-near, (gap*mask).sum(1)/count-near,
            ((gap == 0) & mask).sum(1)/count, ((gap <= 1) & mask).sum(1)/count,
            ((gap == escape[:, None]) & mask).sum(1)/count,
            ((gap > near[:, None]) & mask).sum(1)/count,
            (u+v).max(1)-da-db, (gap == 0).all(1), escape <= 1,
            np.max(deg[o] * (gap == escape[:, None]), axis=1)/4,
        ])
        return np.column_stack(features).astype(np.float32)


def network(n_features):
    return nn.Sequential(nn.Linear(n_features, 64), nn.SiLU(), nn.Linear(64, 32),
                         nn.SiLU(), nn.Linear(32, 1))


def objective(logits, regret):
    """Set likelihood plus expected clipped cost. Illegal moves have sentinel 255."""
    scores = logits.masked_fill(regret == 255, -torch.inf)
    best = scores.masked_fill(regret != 0, -torch.inf)
    nll = scores.logsumexp(dim=1) - best.logsumexp(dim=1)
    cost = (scores.softmax(dim=1) * regret.clamp(max=10)).sum(dim=1)
    return (nll + 0.2 * cost).mean()


class Controller:
    """One independent visit history per episode. Drop it when the batch ends."""

    def __init__(self, graph, model, penalty=PENALTY):
        self.graph = graph
        self.model = model
        self.penalty = penalty
        self.history = {}

    @torch.inference_mode()
    def choose(self, active):
        x, legal = self.graph.encode(active[:, 1:])
        scores = self.model(torch.from_numpy(x)).squeeze(-1).numpy()
        scores[~legal] = -np.inf
        actions = np.empty(len(active), dtype=np.int32)
        repeated = np.zeros(len(active), dtype=bool)
        changed = np.zeros(len(active), dtype=bool)
        for i, row in enumerate(active):
            key = tuple(row)  # start ID and three positions
            counts = self.history.get(key)
            greedy = scores[i].argmax()
            if counts is None:
                counts = self.history[key] = np.zeros(16, dtype=np.uint8)
            else:
                repeated[i] = True
            actions[i] = (scores[i] - self.penalty * counts).argmax() if repeated[i] else greedy
            changed[i] = actions[i] != greedy
            counts[actions[i]] += 1
        return actions, repeated, changed
