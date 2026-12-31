"""Centralized pursuit on the graph of possible joint actions.

Node a0 + 4*a1 represents a move pair with the same 43 geometry features
as the feature-only policy. An edge changes exactly one pursuer's move.
Two rounds of learned updates let an action compare itself to unilateral
alternatives and then to pairs that change both moves. We share parameters
across nodes and both edge directions to preserve pursuer-swap equivariance.
Aggregation takes the mean over legal neighbors, with zero for isolated nodes.

The graph represents action alternatives. Maze connectivity enters through
the existing node features. There is no cell-level message passing, agent
communication or observation of the evader's intended move. Callers must
mask illegal actions before argmax, as in the feature-only policy.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .policy import network


class GNNImitation(nn.Module):
    """Score joint moves from [batch, 16, features] with two message passes."""

    def __init__(self, features=43):
        super().__init__()
        actions = torch.arange(16)
        rows, cols = actions // 4, actions % 4
        edges = (rows[:, None] == rows) ^ (cols[:, None] == cols)
        self.register_buffer("edges", edges.float(), persistent=False)
        self.layers = nn.ModuleList([
            nn.Linear(2 * features, 32),
            nn.Linear(2 * 32, 32),
            nn.Linear(32, 1),
        ])

    def neighbors(self, legal):
        """Return row-normalized adjacency on each state's induced legal graph."""
        edges = self.edges * legal[:, None, :]
        edges = edges * legal[:, :, None]
        return edges / edges.sum(-1, keepdim=True).clamp_min(1)

    def forward(self, x):
        # Positive current nearest distance marks legal, nonterminal pairs.
        legal = x[..., 0] > 0
        adj = self.neighbors(legal)
        h = x.masked_fill(~legal[..., None], 0)
        for i in range(2):
            messages = torch.bmm(adj, h)
            h = F.silu(self.layers[i](torch.cat((h, messages), dim=-1)))
        return self.layers[2](h).masked_fill(~legal[..., None], 0)


class GNNJointQ(nn.Module):
    """A graph advantage stream with the original pooled-state value stream."""

    def __init__(self, count=16, teacher=None):
        super().__init__()
        from .rl import expand_head

        if count not in (1, 16):
            raise ValueError("Expected one scalar or 16 return quantiles")
        self.count = count
        self.advantage = GNNImitation()
        self.value = network(43)
        if teacher is not None:
            self.advantage.load_state_dict(teacher.state_dict())
        # Both initialization conditions consume the same random draws.
        expand_head(self.advantage.layers, count, .025 if teacher is not None else 1.)
        expand_head(self.value, count, 1.)

    def distribution(self, x):
        legal = x[..., :1] > 0
        size = legal.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = x.masked_fill(~legal, 0).sum(dim=1, keepdim=True) / size
        advantage = self.advantage(x)
        baseline = advantage.sum(dim=1, keepdim=True) / size
        return self.value(pooled) + (advantage - baseline)

    def forward(self, x):
        return self.distribution(x).mean(dim=-1, keepdim=True)
