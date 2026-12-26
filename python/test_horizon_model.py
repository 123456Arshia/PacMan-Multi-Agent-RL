"""Synthetic parity, support, target shift and gradient checks."""
from copy import deepcopy
import unittest

import torch
from torch.nn import functional as F

from hybrid_study.model import HybridQ, hybrid_loss, hybrid_targets
from horizon_study.model import HorizonQ, objective, targets
from pursuit.gnn import GNNImitation
from pursuit.rl import legal_mask


def states():
    x = torch.rand(5, 16, 43) + .1
    x[:, :2] = 0
    return x


class HorizonTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)

    def test_original_one_step_loss_and_gradients(self):
        original = HybridQ(GNNImitation())
        # Simulate trained time heads rather than relying on uniform initialization.
        with torch.no_grad():
            original.advantage.layers[-1].weight[1:].normal_(std=.05)
            original.value[-1].bias[1:].normal_()
        lagged = HybridQ()
        online, frozen = HorizonQ(), HorizonQ()
        online.load_state_dict(original.state_dict())
        frozen.load_state_dict(lagged.state_dict())
        x, nxt = states(), states()
        remaining = torch.tensor([100, 41, 3, 1, 1])
        span = torch.ones(5, dtype=torch.long)
        done = torch.tensor([False, False, False, True, True])
        nxt[done] = 0
        actions = torch.tensor([2, 4, 5, 8, 10])
        reward = torch.tensor([-.1, .1, 0., .45, -.1])
        won = done & (reward > 0)
        old = hybrid_targets(original, lagged, nxt, reward, done)
        goal = targets(online, frozen, nxt, remaining, span, done, won)
        loss, tv = objective(online, frozen, None, x, actions, nxt, remaining, span,
                             done, won, torch.full((5,), -1))
        reference = hybrid_loss(original, lagged, x, actions, nxt, reward, done)
        torch.testing.assert_close(goal, old, atol=0, rtol=0)
        torch.testing.assert_close(online(x, remaining), original(x), atol=0, rtol=0)
        torch.testing.assert_close(loss.mean(), reference, atol=0, rtol=0)
        forecast = original.distribution(x)[torch.arange(5), actions]
        torch.testing.assert_close(tv, .5 * (forecast - old).abs().sum(1))
        self.assertFalse(tv.requires_grad)
        self.assertEqual(tv.shape, (5,))
        self.assertTrue(((tv >= 0) & (tv <= 1)).all())
        loss.mean().backward()
        reference.backward()
        for a, b in zip(online.parameters(), original.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=0, rtol=0)

    def test_clock_preserves_teacher_and_both_graph_feature_blocks(self):
        teacher = GNNImitation()
        x = states()
        left = torch.tensor([100, 60, 20, 10, 1])
        torch.manual_seed(2)
        original = HybridQ(teacher)
        torch.manual_seed(2)
        model = HorizonQ(teacher, clock=True)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 16554)
        self.assertEqual(sum(p.numel() for p in HorizonQ(mask=True).parameters()), 16426)
        torch.testing.assert_close(model.logits(x, left), original.logits(x))
        self.assertFalse(model.value[0].weight[:, -1].any())
        self.assertFalse(model.advantage.layers[0].weight[:, [43, 87]].any())
        model(x, left).sum().backward()
        self.assertTrue(model.value[0].weight.grad[:, -1].abs().sum() > 0)
        self.assertTrue((model.advantage.layers[0].weight.grad[:, [43, 87]].abs().sum(0) > 0).all())
        with torch.no_grad():
            model.value[0].weight[:, -1] = .25
        self.assertFalse(torch.equal(model(x, left), model(x, left.flip(0))))

    def test_finite_support_and_terminal_padding(self):
        model = HorizonQ(clock=True, mask=True)
        x = states()
        x[-1] = 0
        left = torch.tensor([100, 38, 2, 1, 0], dtype=torch.uint8)
        law = model.distribution(x, left)
        self.assertEqual(law.shape, (5, 16, 101))
        self.assertTrue(law.isfinite().all())
        torch.testing.assert_close(law.sum(-1), torch.ones(5, 16))
        self.assertFalse(law.masked_select(torch.arange(101) > left[:, None, None]).any())
        torch.testing.assert_close(law[-1, :, 0], torch.ones(16))
        expected = (law[..., 1:] * model.discounts).sum(-1, keepdim=True)
        torch.testing.assert_close(model(x, left), expected)

    def test_multistep_shift_legal_selection_and_absorbing_states(self):
        left = torch.tensor([100, 51, 4, 2, 9])
        spans = torch.tensor([5, 2, 4, 2, 3], dtype=torch.uint8)

        class Online:
            def __call__(self, x, remaining):
                torch.testing.assert_close(remaining, left - spans)
                scores = x.new_zeros(len(x), 16, 1)
                scores[:, 0] = 99  # illegal
                scores[:, 3] = 1
                return scores

        class Lagged:
            def distribution(self, x, remaining):
                torch.testing.assert_close(remaining, left - spans)
                z = x.new_zeros(len(x), 16, 101)
                z[:, :, 1] = 1  # the lagged network prefers another move
                z[:, 3, [0, 1, 95, 96, 99]] = x.new_tensor([.1, .2, .3, .15, .25])
                z[2:] = torch.nan
                return z

        nxt = states()
        nxt[2:] = 0
        done = torch.tensor([False, False, True, True, True])
        won = torch.tensor([False, False, True, False, True])
        y = targets(Online(), Lagged(), nxt, left, spans, done, won)
        expected = torch.zeros(5, 101)
        expected[0, [0, 6, 100]] = torch.tensor([.5, .2, .3])
        expected[1, [0, 3, 97, 98]] = torch.tensor([.35, .2, .3, .15])
        expected[2, 4] = expected[3, 0] = expected[4, 3] = 1
        torch.testing.assert_close(y, expected)

    def test_auxiliary_losses_and_priority_independence(self):
        x, nxt = states(), states()
        teacher = GNNImitation()
        online = HorizonQ(clock=True, mask=True)
        target = deepcopy(online)
        actions = torch.tensor([4, 7, 6, 2, 5])
        remaining = torch.tensor([44, 21, 6, 4, 2])
        spans = torch.tensor([5, 4, 5, 4, 2])
        done = torch.tensor([False, False, False, True, True])
        won = torch.tensor([False, False, False, False, True])
        outcome = torch.tensor([-1, 0, 1, 0, 1])
        nxt[done] = 0
        args = (online, target, teacher, x, actions, nxt, remaining, spans, done, won, outcome)
        basic, prior = objective(*args)
        full, tv = objective(*args, imitate=True, calibrate=True)
        legal = legal_mask(x)
        t = teacher(x).squeeze(-1).masked_fill(~legal, -torch.inf)
        s = (online(x, remaining).squeeze(-1) / .05).masked_fill(~legal, -torch.inf)
        # Only compare the legal subspace to avoid 0 * log(0) in the reference.
        kl = F.kl_div(s[:, 2:].log_softmax(1), t[:, 2:].softmax(1), reduction="none").sum(1)
        prob = 1 - online.distribution(x, remaining)[torch.arange(5), actions, 0]
        brier = (prob - outcome).square().masked_fill(outcome == -1, 0.)
        torch.testing.assert_close(full, basic + .1 * kl + brier)
        torch.testing.assert_close(tv, prior, rtol=0, atol=0)
        self.assertTrue(full.isfinite().all())
        self.assertFalse(tv.requires_grad)
        full.mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in online.parameters()))
        self.assertTrue(all(p.grad is None for p in target.parameters()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertFalse(online.value[-1].bias.grad[45:].any())


if __name__ == "__main__":
    unittest.main()
