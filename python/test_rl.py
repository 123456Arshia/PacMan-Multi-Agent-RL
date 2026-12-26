"""Synthetic tests of the RL objectives, replay and transition accounting."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pursuit.policy import Graph, network
from pursuit.returns import annotate, forecasts
from pursuit.rl import GAMMA, FEATURES, JointQ, Learner, legal_mask, quantile_loss, targets
from pursuit.rl_train import Replay, collect, potential


def inputs():
    x = torch.zeros(4, 16, FEATURES)
    x[:, 1:4, :] = torch.rand(4, 3, FEATURES) + 0.1
    return x


class Values(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2)

    def test_double_selection_and_terminal(self):
        # Illegal action 0 is the biggest. Action 1 wins online but 2 wins in target.
        class Online:
            def __call__(self, x):
                scores = torch.zeros(len(x), 16, 1)
                scores[:, :3, 0] = torch.tensor([999., 2., 1.])
                return scores

        class Target:
            def distribution(self, x):
                q = torch.full((len(x), 16, 2), 100.)
                q[:, 1] = torch.tensor([1., 3.])
                return q

        x = inputs()[:2]
        x[1] = 0
        goal = targets(Online(), Target(), x, torch.tensor([.25, -.5]), torch.tensor([False, True]))
        torch.testing.assert_close(goal, torch.tensor([[.25+GAMMA, .25+3*GAMMA], [-.5, -.5]]))

    def test_quantile_huber_both_signs_all_pairs(self):
        pred = torch.tensor([[0., .2]], requires_grad=True)
        y = torch.tensor([[.05, .4]], requires_grad=True)
        # rows are taus .25 and .75, columns are target samples
        expected = (.25*.0125 + .25*.35 + .25*.1 + .75*.15)/4
        loss = quantile_loss(pred, y)
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertIsNone(y.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_warm_start_advantage_and_identical_value_stream(self):
        x = inputs()
        teacher = network(FEATURES)
        with self.assertRaisesRegex(ValueError, "imitation"):
            Learner("warm_qr")
        torch.manual_seed(17)
        cold = JointQ("qr")
        torch.manual_seed(17)
        warm = JointQ("warm_qr", teacher)
        torch.testing.assert_close(warm.value(x), cold.value(x))
        expected = teacher(x).squeeze(-1)
        score = warm(x).squeeze(-1)
        torch.testing.assert_close(score[:, 1:4] - score[:, 1:2],
                                   .025*(expected[:, 1:4]-expected[:, 1:2]))
        illegal = ~legal_mask(x)
        self.assertTrue(torch.equal(score.masked_fill(illegal, -torch.inf).argmax(1),
                                    expected.masked_fill(illegal, -torch.inf).argmax(1)))

    def test_weight_updates_and_target_lag(self):
        x = inputs()
        teacher = network(FEATURES)
        for method in ("dqn", "qr", "warm_qr"):
            agent = Learner(method, teacher if method == "warm_qr" else None)
            examples = (x, torch.ones(4, dtype=torch.long), x, torch.ones(4),
                        torch.tensor([0, 0, 1, 1], dtype=torch.bool))
            self.assertGreater(agent.update(*examples), 0)
            self.assertFalse(torch.equal(agent.online(x), agent.target(x)))
            self.assertTrue(all(p.grad is None for p in agent.target.parameters()))
            if method != "dqn":
                self.assertEqual(agent.online.distribution(x).shape, (4, 16, 16))
                self.assertGreater(agent.online.distribution(x).std(-1).mean().item(), 0.)
            agent.updates = 99
            agent.update(*examples)
            torch.testing.assert_close(agent.online(x), agent.target(x))


class Collection(unittest.TestCase):
    def test_forecasts_use_legal_means_and_restore_potential(self):
        class Distribution:
            def distribution(self, x):
                out = torch.full((len(x), 16, 2), 10.)  # illegal move pairs
                out[:, 0, :] = torch.tensor([-.1, .9])
                out[:, 1, :] = torch.tensor([.45, .55])
                return out

        cells = np.arange(6, dtype=np.int16)
        nb = np.full((6, 4), -1, np.int16)
        nb[:, 0] = (cells+1) % len(cells)
        nb[2, 1] = 1
        graph = Graph(nb, np.abs(cells[:, None]-cells))
        pos = np.array([[0, 2, 4]], dtype=np.int32)
        pred = forecasts(Distribution(), graph, pos)
        np.testing.assert_allclose(pred[0], [.45, .55]+potential(graph, pos), atol=1e-6)

    def test_distribution_diagnostics(self):
        row = dict(start_id=0, steps=1, captured=1)
        annotate([row], np.ones((1, 16)))
        self.assertEqual(float(row["quantile_score"]), 0.)
        self.assertEqual(row["crossing_pairs"], 0)
        annotate([row], np.zeros((1, 16)))
        self.assertAlmostEqual(float(row["quantile_score"]), 1.)
        annotate([row], np.arange(16)[None, ::-1])
        self.assertEqual(row["crossing_pairs"], 15)
        annotate([row], np.array([[.25]]))
        self.assertEqual(row["quantile_score"], "")

    def test_middle_episode_ends_and_potential_telescopes(self):
        # Nonconsecutive stream IDs, a middle-row capture and one terminal of each kind.
        cells = np.arange(6, dtype=np.int16)
        nb = np.full((6, 4), -1, np.int16)
        nb[:, 0] = (cells+1) % len(cells)
        graph = Graph(nb, np.abs(cells[:, None]-cells))
        start = np.array([[10, 1, 3, 4], [21, 2, 4, 0], [32, 0, 1, 5]], dtype=np.int32)
        nxt = np.array([[10, 1, 4, 5], [32, 0, 2, 3]], dtype=np.int32)

        class Batch:
            def reset(self, path):
                self.t = 0
                return start

            def step(self, action):
                self.t += 1
                if np.any(action):
                    raise AssertionError("Illegal action")
                if self.t == 1:
                    return nxt, [21], []
                return np.empty((0, 4), dtype=np.int32), [32], [10]

        buf = Replay(5)
        with patch("pursuit.rl_train.N_STARTS", 3):
            wins = collect(Batch(), graph, None, JointQ("qr"), buf, .8, np.random.default_rng(4))
        self.assertEqual((wins, buf.total), (2, 5))
        np.testing.assert_array_equal(buf.done, [False, True, False, True, True])
        self.assertFalse(np.any(buf.nxt[buf.done]))
        np.testing.assert_array_equal(buf.nxt[[0, 2]], buf.x[[3, 4]])
        returns = buf.reward[:3].copy()
        returns[[0, 2]] += GAMMA*buf.reward[3:]
        np.testing.assert_allclose(returns + potential(graph, start[:, 1:]), [0., 1., GAMMA], atol=1e-6)

    def test_replay_wrap_preserves_tuples(self):
        replay = Replay(4)
        for start in (0, 3):
            ids = np.arange(start, start+3)
            features = np.ones((3, 16, FEATURES), dtype=np.float32) * ids[:, None, None]
            replay.insert(features, ids, features+1, ids/10, ids % 2)
        self.assertEqual(set(replay.action), {2, 3, 4, 5})
        x, act, nxt, reward, done = replay.sample(np.random.default_rng(22))
        torch.testing.assert_close(x[:, 0, 0], act.float())
        torch.testing.assert_close(nxt, x+1)
        torch.testing.assert_close(reward, act.float()/10)
        self.assertTrue(torch.equal(done, act % 2 == 1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
