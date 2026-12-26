"""Deterministic replay checks with nonconsecutive and dropping start IDs."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from horizon_study.replay import Replay, collect
from pursuit import rl_train


class Graph:
    ids = np.arange(101, dtype=np.int16)
    distance = np.abs(ids[:, None] - ids)

    def encode(self, positions):
        # Each saved tensor identifies its episode and timestep directly.
        x = np.zeros((len(positions), 16, 43), np.float32)
        x[:, 2:5, 0] = (positions[:, 0] + 1000 * positions[:, 1])[:, None]
        return x, x[..., 0] > 0


class Batch:
    def __init__(self, timeout=False):
        self.timeout = timeout

    def active(self):
        return np.array([[i, self.time, 1] for i in self.ids], dtype=np.int32).reshape(-1, 3)

    def rows(self):
        return np.column_stack((np.asarray(self.ids, np.int32), self.active()))

    def reset(self, starts):
        self.time = 0
        self.ids = [10, 24, 39, 100]
        return self.rows()

    def restrict_batch(self, n):
        self.ids = self.ids[:n]

    def step(self, actions):
        if len(actions) != len(self.ids) or not np.isin(actions, [2, 3, 4]).all():
            raise AssertionError("Illegal or missing action")
        self.time += 1
        captured = {1: 24, 3: 10, 4: 39}.get(self.time)
        won = []
        if not self.timeout and captured in self.ids:
            won = [captured]
            self.ids.remove(captured)
        lost = []
        if self.time == 100:
            lost, self.ids = self.ids, []
        return self.rows(), won, lost


def actor(x, remaining):
    if not (x[:, 2, 0] // 1000 == 100 - remaining).all():
        raise AssertionError("Incorrect clock")
    scores = torch.zeros(len(x), 16, 1)
    scores[:, 0] = 9  # illegal
    scores[:, 3] = 1
    return scores


def run(buffer, budget=11, timeout=False):
    with patch("horizon_study.replay.N_STARTS", 4):
        return collect(Batch(timeout), Graph(), None, actor, buffer,
                       .6, np.random.default_rng(47), max_steps=budget)


class ReplayTests(unittest.TestCase):
    def test_short_spans_and_eventual_outcomes(self):
        buf = Replay(11, nstep=2)
        self.assertEqual(run(buf), 3)
        self.assertEqual(buf.total, 11)
        # 4 active, then 3, then 3, then 1 of the final 2 due to budget.
        np.testing.assert_array_equal(buf.x[:, 2, 0],
                                      [10, 24, 39, 100, 1010, 1039, 1100, 2010, 2039, 2100, 3039])
        np.testing.assert_array_equal(buf.remaining, [100]*4 + [99]*3 + [98]*3 + [97])
        np.testing.assert_array_equal(buf.span, [2, 1, 2, 2, 2, 2, 2, 1, 2, 1, 1])
        np.testing.assert_array_equal(buf.nxt[:, 2, 0],
                                      [2010, 0, 2039, 2100, 0, 3039, 3100, 0, 0, 3100, 0])
        np.testing.assert_array_equal(buf.done, [0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1])
        np.testing.assert_array_equal(buf.won, buf.done)
        # Start 10 eventually wins after the first row's two-step span.
        # Start 100 loses its fourth action to truncation, so stays unknown.
        np.testing.assert_array_equal(buf.outcome, [1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1])

    def test_genuine_timeout_vs_truncation(self):
        buf = Replay(400, nstep=5)
        self.assertEqual(run(buf, 400, timeout=True), 0)
        self.assertEqual(buf.total, 400)
        np.testing.assert_array_equal(buf.outcome, 0)
        self.assertFalse(buf.won.any())
        np.testing.assert_array_equal(buf.done, buf.remaining <= 5)
        np.testing.assert_array_equal(buf.span, np.minimum(buf.remaining, 5))
        self.assertFalse(buf.nxt[buf.done].any())
        clipped = Replay(396, nstep=5)
        run(clipped, 396, timeout=True)
        np.testing.assert_array_equal(clipped.outcome, -1)
        self.assertFalse(clipped.done.any())
        np.testing.assert_array_equal(clipped.span, np.minimum(clipped.remaining - 1, 5))
        np.testing.assert_array_equal(clipped.nxt[-4:, 2, 0], [99010, 99024, 99039, 99100])

    def test_one_step_parity_and_uniform_sampling(self):
        buf, original = Replay(11), rl_train.Replay(11)
        run(buf)
        with patch("pursuit.rl_train.N_STARTS", 4):
            rl_train.collect(Batch(), Graph(), None, lambda x: actor(x, 100 - x[:, 2, 0] // 1000),
                             original, .6, np.random.default_rng(47), max_steps=11)
        for key in ("x", "action", "nxt", "done"):
            np.testing.assert_array_equal(getattr(buf, key), getattr(original, key))
        np.testing.assert_array_equal(buf.won, original.done & (original.reward > 0))
        idx, weights, rows = buf.sample(np.random.default_rng(18), .5, size=32)
        np.testing.assert_array_equal(idx, np.random.default_rng(18).integers(0, 11, 32))
        torch.testing.assert_close(weights, torch.ones(32))
        self.assertEqual([v.dtype for v in rows], [torch.float32, torch.long, torch.float32,
                         torch.long, torch.long, torch.bool, torch.bool, torch.float32])
        self.assertTrue(all(v.device.type == "cpu" for v in rows))
        for i, table in enumerate((buf.x, buf.action, buf.nxt, buf.remaining, buf.span,
                                   buf.done, buf.won, buf.outcome)):
            np.testing.assert_array_equal(rows[i].numpy(), table[idx])

    def test_oversized_block_wrap_and_new_priorities(self):
        buf = Replay(5, nstep=2, priority=True)
        run(buf)
        self.assertEqual(buf.total, 11)
        np.testing.assert_array_equal(buf.x[:, 2, 0], [3039, 1100, 2010, 2039, 2100])
        np.testing.assert_array_equal(buf.nxt[:, 2, 0], [0, 3100, 0, 0, 3100])
        buf.update(np.arange(5), np.zeros(5))
        run(buf, 2)
        self.assertEqual(buf.total, 13)
        np.testing.assert_array_equal(buf.priorities, [0, 1, 1, 0, 0])
        np.testing.assert_array_equal(buf.x[:, 2, 0], [3039, 10, 24, 2039, 2100])
        np.testing.assert_array_equal(buf.nxt[:, 2, 0], [0, 1010, 0, 0, 3100])
        np.testing.assert_array_equal(buf.outcome, [1, -1, 1, 1, -1])

    def test_priority_draws_and_weights(self):
        buf = Replay(20, priority=True)
        run(buf, 4)
        buf.update(np.array([0, 1, 1, 2, 3]), np.array([0, .25, .125, .5, 1]))
        expected = (np.array([0., .25, .5, 1.]) + .001)**.6
        expected /= expected.sum()
        idx, weights, _ = buf.sample(np.random.default_rng(10), .75, size=96)
        draws = np.random.default_rng(10).choice(4, size=96, p=expected)
        np.testing.assert_array_equal(idx, draws)
        ref = (4 * expected[draws])**(-.75)
        torch.testing.assert_close(weights, torch.tensor(ref/ref.max(), dtype=torch.float32))
        with self.assertRaises(ValueError):
            buf.update(np.array([1]), np.array([np.nan]))


if __name__ == "__main__":
    unittest.main()
