"""A finite-horizon capture critic and replay objectives for the horizon study.

Outcome 0 represents a timeout and k > 0 a capture k moves from the input state.
The clock can enter the network as a feature, restrict its time support, or both.
"""
import torch
from torch import nn
from torch.nn import functional as F

from hybrid_study.model import HORIZON, HybridQ
from pursuit.rl import legal_mask


def _extend(layer, blocks):
    """Append a zero weight to each feature block, preserving the initialization."""
    # Each GNN input has two blocks, node features and neighbor means.
    w = layer.weight.detach().reshape(layer.out_features, blocks, -1)
    layer.weight = nn.Parameter(F.pad(w, (0, 1)).flatten(1))
    layer.in_features = layer.weight.shape[1]


def _law(logits):
    capture = logits[..., :1]
    times = logits[..., 1:].softmax(-1)
    return torch.cat(((-capture).sigmoid(), capture.sigmoid() * times), dim=-1)


class HorizonQ(HybridQ):
    """A HybridQ that accepts integer moves remaining per batch element."""

    def __init__(self, teacher=None, *, clock=False, mask=False):
        super().__init__(teacher)
        self.clock = clock
        self.mask = mask
        if clock:
            _extend(self.value[0], 1)
            _extend(self.advantage.layers[0], 2)
        self.register_buffer("steps", torch.arange(HORIZON + 1), persistent=False)

    def logits(self, x, remaining):
        if self.clock:
            clock = remaining.to(x.dtype)[:, None, None] / HORIZON
            x = torch.cat((x, clock.expand_as(x[..., :1])), dim=-1)
        logits = super().logits(x)
        if self.mask:
            # At remaining=0 all logits, including the capture logit, take the
            # finite minimum. This gives zero capture and a finite softmax on
            # padded rows. A finite floor also keeps zero-mass CE terms finite.
            limit = remaining.long()[:, None, None].clamp_min(0)
            invalid = (self.steps > limit) | (limit == 0)
            logits = logits.masked_fill(invalid, torch.finfo(logits.dtype).min)
        return logits

    def distribution(self, x, remaining):
        return _law(self.logits(x, remaining))

    def expected(self, logits):
        times = logits[..., 1:].softmax(-1)
        return logits[..., :1].sigmoid() * (times * self.discounts).sum(-1, keepdim=True)

    def forward(self, x, remaining):
        return self.expected(self.logits(x, remaining))


@torch.no_grad()
def targets(online, target, nxt, remaining, span, done, won):
    """Shift a Double DQN target by each transition's realized span in moves."""
    span = span.long()
    done, won = done.bool(), won.bool()
    left = remaining.long() - span
    scores = online(nxt, left).squeeze(-1).masked_fill(~legal_mask(nxt), -torch.inf)
    actions = scores.argmax(1)
    future = target.distribution(nxt, left)[torch.arange(len(nxt), device=nxt.device), actions]

    # Gather avoids overlapping scatter writes and works with deterministic CUDA.
    steps = torch.arange(1, HORIZON + 1, device=nxt.device)
    source = steps - span[:, None]
    later = future.gather(1, source.clamp_min(0)).masked_fill(source <= 0, 0.)
    overflow = future[:, 1:].masked_fill(steps + span[:, None] <= HORIZON, 0.).sum(1)
    timeout = torch.where(done, (~won).to(future.dtype), future[:, 0] + overflow)
    terminal = (won[:, None] & (steps == span[:, None])).to(future.dtype)
    captures = torch.where(done[:, None], terminal, later)
    return torch.cat((timeout[:, None], captures), dim=1)


def _imitation(teacher, x, scores):
    """KL from the frozen teacher to a temperature-scaled legal action policy."""
    illegal = ~legal_mask(x)
    with torch.no_grad():
        logits = teacher(x).squeeze(-1)
        expert = F.log_softmax(logits.masked_fill(illegal, torch.finfo(logits.dtype).min), dim=1)
    student = F.log_softmax((scores / .05).masked_fill(illegal, torch.finfo(scores.dtype).min), dim=1)
    return (expert.exp() * (expert - student).masked_fill(illegal, 0.)).sum(1)


def objective(online, target, teacher, x, actions, nxt, remaining, span, done, won, outcome,
              *, imitate=False, calibrate=False):
    """Return per-row NLL plus auxiliaries and detached Bellman TV priorities.

    Outcome is the full-episode capture label. A negative label denotes an
    incomplete trajectory and contributes no calibration penalty.
    """
    goal = targets(online, target, nxt, remaining, span, done, won)
    all_logits = online.logits(x, remaining)
    logits = all_logits[torch.arange(len(x), device=x.device), actions.long()]
    capture = goal[:, 1:].sum(1)
    binary = F.binary_cross_entropy_with_logits(logits[:, 0], capture, reduction="none")
    timing = -(goal[:, 1:] * F.log_softmax(logits[:, 1:], dim=1)).sum(1)
    loss = binary + timing
    if imitate:
        scores = online.expected(all_logits).squeeze(-1)
        loss = loss + .1 * _imitation(teacher, x, scores)
    if calibrate:
        brier = (logits[:, 0].sigmoid() - outcome.to(logits.dtype)).square()
        loss = loss + brier.masked_fill(outcome < 0, 0.)
    priority = .5 * (_law(logits.detach()) - goal).abs().sum(1)
    return loss, priority
