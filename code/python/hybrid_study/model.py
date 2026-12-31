"""Joint-action GNN for probability of capture and conditional time to capture.

Outcome index 0 means timeout. Index k in [1, 100] means capture on the kth
transition from the current state. The critic predicts unshaped returns.
The replay buffer's shaped reward is used only to identify terminal captures.
"""
import torch
from torch import nn
from torch.nn import functional as F

from pursuit.gnn import GNNJointQ
from pursuit.rl import GAMMA, legal_mask


HORIZON = 100


@torch.no_grad()
def _head(scalar, scale=1.):
    """Keep the scalar prediction in logit zero and start conditional times uniformly."""
    head = nn.Linear(scalar.in_features, HORIZON + 1, device=scalar.weight.device,
                     dtype=scalar.weight.dtype)
    head.weight.zero_()
    head.bias.zero_()
    head.weight[:1].copy_(scalar.weight * scale)
    head.bias[:1].copy_(scalar.bias * scale)
    return head


class HybridQ(GNNJointQ):
    """A dueling GNN with one capture logit and 100 conditional time logits."""

    def __init__(self, teacher=None):
        super().__init__(count=1, teacher=teacher)
        self.count = HORIZON + 1
        # GNNJointQ already scales copied imitation scores by .025.
        scale = .20 / .025 if teacher is not None else 1.
        self.advantage.layers[-1] = _head(self.advantage.layers[-1], scale)
        self.value[-1] = _head(self.value[-1])
        self.register_buffer("discounts", torch.tensor([GAMMA ** i for i in range(HORIZON)]))

    def logits(self, x):
        return super().distribution(x)

    def distribution(self, x):
        logits = self.logits(x)
        capture = logits[..., :1]
        times = logits[..., 1:].softmax(-1)
        return torch.cat(((-capture).sigmoid(), capture.sigmoid() * times), dim=-1)

    def forward(self, x):
        # A capture on the current transition pays one before any discount.
        logits = self.logits(x)
        conditional = (logits[..., 1:].softmax(-1) * self.discounts).sum(-1, keepdim=True)
        return logits[..., :1].sigmoid() * conditional


@torch.no_grad()
def hybrid_targets(online, target, nxt, reward, done):
    """Select via legal online means, then shift the corresponding target law."""
    legal = legal_mask(nxt)
    if ((~done) & ~legal.any(1)).any():
        raise ValueError("Missing legal action for a continuing transition")
    scores = online(nxt).squeeze(-1).masked_fill(~legal, -torch.inf)
    actions = scores.argmax(1)
    future = target.distribution(nxt)[torch.arange(len(nxt), device=nxt.device), actions]

    # At termination shaped reward is capture_indicator - potential(state).
    # The potential is in [0, .75], so positive terminal reward means capture.
    won = reward > 0
    timeout = torch.where(done, (~won).to(future.dtype), future[:, 0] + future[:, -1])
    immediate = (done & won).to(future.dtype)
    later = future[:, 1:-1].masked_fill(done[:, None], 0.)
    return torch.cat((timeout[:, None], immediate[:, None], later), dim=1)


def hybrid_loss(online, target, x, actions, nxt, reward, done):
    """Cross entropy of the joint law, with no time penalty on timeout mass."""
    goal = hybrid_targets(online, target, nxt, reward, done)
    logits = online.logits(x)[torch.arange(len(x), device=x.device), actions]
    capture = goal[:, 1:].sum(1)
    binary = F.binary_cross_entropy_with_logits(logits[:, 0], capture, reduction="none")
    # The joint masses already include P(capture). No division by zero on timeout.
    timing = -(goal[:, 1:] * F.log_softmax(logits[:, 1:], dim=1)).sum(1)
    return (binary + timing).mean()
