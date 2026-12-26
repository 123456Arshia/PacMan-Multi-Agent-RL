"""Small synthetic checks for the capture and conditional-time critic."""
from copy import deepcopy
import math
import unittest

import torch

from hybrid_study.model import HybridQ, hybrid_loss, hybrid_targets
from pursuit.gnn import GNNImitation
from pursuit.rl import legal_mask


def fixture():
    x = torch.rand(5, 16, 43) + .1
    x[:, :2] = 0
    return x


class HybridTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)

    def test_warm_initialization_and_ranking(self):
        x = fixture()
        teacher = GNNImitation()
        torch.manual_seed(12)
        model = HybridQ(teacher)
        torch.manual_seed(12)
        cold = HybridQ()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 16426)
        torch.testing.assert_close(model.value.state_dict(), cold.value.state_dict())
        z = model.distribution(x)
        self.assertEqual(z.shape, (5, 16, 101))
        self.assertFalse((z < 0).any())
        torch.testing.assert_close(z.sum(-1), torch.ones(5, 16))
        torch.testing.assert_close(z[..., 1:], z[..., 1:2].expand(-1, -1, 100))
        logit = model.logits(x)
        self.assertFalse(logit[..., 1:].any())
        original = teacher(x)
        torch.testing.assert_close(logit[:, 2:, :1] - logit[:, 2:3, :1],
                                   .20 * (original[:, 2:] - original[:, 2:3]))
        scores = model(x)
        self.assertEqual(scores.shape, (5, 16, 1))
        illegal = ~legal_mask(x)[..., None]
        self.assertTrue(torch.equal(original.masked_fill(illegal, -torch.inf).argmax(1),
                                    scores.masked_fill(illegal, -torch.inf).argmax(1)))
        cold.load_state_dict(model.state_dict())
        torch.testing.assert_close(cold(x), scores)

    def test_discount_and_conditional_time(self):
        x = fixture()
        model = HybridQ()
        with torch.no_grad():
            model.advantage.layers[-1].weight.zero_()
            model.advantage.layers[-1].bias.zero_()
            model.value[-1].weight.zero_()
            model.value[-1].bias.fill_(-1000.)
            model.value[-1].bias[0] = math.log(3)
            model.value[-1].bias[1] = 0.
            model.value[-1].bias[100] = 0.
        z = model.distribution(x)
        torch.testing.assert_close(z[..., 0], torch.full((5, 16), .25))
        torch.testing.assert_close(z[..., 1], torch.full((5, 16), .375))
        torch.testing.assert_close(z[..., 100], torch.full((5, 16), .375))
        torch.testing.assert_close(model(x), torch.full((5, 16, 1), .375 * (1 + .99**99)))

    def test_double_selection_shift_and_terminal_mask(self):
        class Online:
            def __call__(self, x):
                scores = x.new_zeros(len(x), 16, 1)
                scores[:, 0] = 100  # illegal
                scores[:, 3] = .8   # online preferred legal move
                return scores

        class Target:
            def distribution(self, x):
                z = x.new_zeros(len(x), 16, 101)
                z[:, :, 1] = 1  # target would prefer any other legal move
                z[:, 3, [0, 1, 99, 100]] = x.new_tensor([.1, .2, .3, .4])
                z[-2:] = torch.nan  # no terminal bootstrap even for invalid padding
                return z

        nxt = fixture()
        nxt[-2:] = 0
        rewards = torch.tensor([.2, -.3, 0., .25, -.1])
        done = torch.tensor([False, False, False, True, True])
        law = hybrid_targets(Online(), Target(), nxt, rewards, done)
        expected = torch.zeros(5, 101)
        expected[:3, [0, 2, 100]] = torch.tensor([.5, .2, .3])
        expected[3, 1] = expected[4, 0] = 1
        torch.testing.assert_close(law, expected)
        with self.assertRaisesRegex(ValueError, "legal action"):
            hybrid_targets(Online(), Target(), nxt, rewards, torch.zeros_like(done))

    def test_soft_target_negative_log_likelihood(self):
        # With a uniform conditional law and P(capture)=.5, one-step shift
        # leaves .495 total capture mass for the continuing transition.
        model = HybridQ()
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        x = fixture()[:3]
        reward = torch.tensor([.35, -.15, .03])
        done = torch.tensor([True, True, False])
        loss = hybrid_loss(model, deepcopy(model), x, torch.tensor([2, 4, 5]), x, reward, done)
        expected = math.log(2) + (1 + .495) * math.log(100) / 3
        self.assertAlmostEqual(loss.item(), expected, places=5)

    def test_gradient_only_through_selected_online_logits(self):
        online = HybridQ(GNNImitation())
        target = deepcopy(online)
        x = fixture().requires_grad_()
        nxt = fixture().requires_grad_()
        actions = torch.tensor([2, 3, 9, 8, 15])
        reward = torch.tensor([.5, -.1, .1, .6, -.3])
        done = torch.tensor([True, True, False, True, False])
        loss = hybrid_loss(online, target, x, actions, nxt, reward, done)
        self.assertEqual(loss.shape, ())
        loss.backward()
        self.assertIsNone(nxt.grad)
        self.assertTrue(all(p.grad is None for p in target.parameters()))
        self.assertTrue(all(p.grad.isfinite().all() for p in online.parameters()))
        self.assertGreater(x.grad.abs().sum().item(), 0.)
        for head in (online.value[-1], online.advantage.layers[-1]):
            self.assertGreater(head.weight.grad[0].abs().sum().item(), 0.)
            self.assertGreater(head.weight.grad[1:].abs().sum().item(), 0.)

    def test_timeout_has_no_timing_gradient(self):
        model = HybridQ()
        x = fixture()[:1]
        loss = hybrid_loss(model, deepcopy(model), x, torch.tensor([2]), torch.zeros_like(x),
                           torch.tensor([0.]), torch.tensor([True]))
        loss.backward()
        self.assertGreater(model.value[-1].bias.grad[0].item(), 0)
        self.assertFalse(model.value[-1].bias.grad[1:].any())


if __name__ == "__main__":
    unittest.main()
