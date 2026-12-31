"""Small in-memory tests. No saved models, generated datasets or rollouts required."""
import hashlib
import io
import math
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from pursuit import data, policy, train


def corridor():
    # Cell indices 0..4, with only LEFT (2) and RIGHT (3) edges.
    ids = np.arange(5, dtype=np.int16)
    links = np.full((5, 4), -1, dtype=np.int16)
    links[1:, 2] = ids[:-1]
    links[:-1, 3] = ids[1:]
    return policy.Graph(links, np.abs(ids[:, None] - ids))


class PolicyTests(unittest.TestCase):
    def test_swap_permutes_features_and_scores(self):
        graph = corridor()
        states = np.array([[2, 0, 3], [4, 1, 2], [0, 3, 3]], dtype=np.int32)
        x, legal = graph.encode(states)
        y, swapped = graph.encode(states[:, [0, 2, 1]])
        # Column j = a0 + 4*a1. Transposing the action grid swaps the two slots.
        perm = np.arange(16).reshape(4, 4).T.ravel()
        np.testing.assert_array_equal(np.flatnonzero(legal[0]), [11, 15])
        np.testing.assert_array_equal(legal, swapped[:, perm])
        np.testing.assert_array_equal(x, y[:, perm])
        self.assertTrue(np.isfinite(x).all())
        model = policy.network(x.shape[-1]).eval()
        with torch.no_grad():
            torch.testing.assert_close(model(torch.from_numpy(x)),
                                       model(torch.from_numpy(y))[:, perm.tolist()])

    def test_set_probability_and_clipped_regret_exclude_illegal_pairs(self):
        # Among four legal actions, the two optimal ones have mass (1+2)/8.
        # The illegal action has a deliberately overwhelming logit.
        logits = torch.tensor([[0., math.log(2), math.log(4), 0., 999.]], dtype=torch.float64)
        regret = torch.tensor([[0, 0, 3, 254, 255]], dtype=torch.uint8)
        expected = math.log(8 / 3) + 0.2 * (4 * 3 + 10) / 8
        self.assertAlmostEqual(policy.objective(logits, regret).item(), expected)
        regret[0, :4] = 0
        self.assertAlmostEqual(policy.objective(logits, regret).item(), 0.)

    def test_history_is_local_to_start_position_and_batch(self):
        def scores(x):
            values = torch.zeros((*x.shape[:2], 1))
            values[:, 0] = 999.  # illegal in this corridor
            values[:, 10] = 3.
            values[:, 11] = 1.5
            return values

        graph = corridor()
        controller = policy.Controller(graph, scores)
        first = np.array([[7, 2, 1, 3]], dtype=np.int32)
        self.assertEqual(controller.choose(first)[0].item(), 10)
        # Another start shares the same positions. Start 7 also visits a new state.
        fresh = np.array([[8, 2, 1, 3], [7, 4, 1, 3]], dtype=np.int32)
        actions, repeated, changed = controller.choose(fresh)
        np.testing.assert_array_equal(actions, [10, 10])
        self.assertFalse(repeated.any() or changed.any())
        actions, repeated, changed = controller.choose(first)
        self.assertEqual(actions.item(), 11)
        self.assertTrue(repeated.item() and changed.item())
        self.assertEqual(controller.choose(first)[0].item(), 10)
        control = policy.Controller(graph, scores, penalty=0)
        self.assertEqual(control.choose(first)[0].item(), 10)
        actions, repeated, changed = control.choose(first)
        self.assertEqual(actions.item(), 10)
        self.assertTrue(repeated.item())
        self.assertFalse(changed.item())
        self.assertFalse(policy.Controller(graph, scores).choose(first)[1].item())


class DataTests(unittest.TestCase):
    def setUp(self):
        # One synthetic row per trajectory start, plus the same number of uniform rows.
        self.n = 12
        self.rows = np.zeros(2 * self.n, dtype=data.RECORD)
        self.rows["kind"][self.n:] = 1
        self.rows["pos"] = [2, 1, 3]
        self.rows["T"] = 1
        self.rows["t"] = np.arange(len(self.rows))
        self.rows["heldout"] = np.tile(np.arange(self.n) % 10 == 0, 2)
        self.rows["heldout"][0] = 2  # held-out position also present in training
        self.rows["regret"] = 255
        self.rows["regret"][:, [10, 11, 14, 15]] = [0, 1, 1, 2]
        self.rows["optimal"] = 1 << 10
        self.rows["legal"] = sum(1 << j for j in (10, 11, 14, 15))

    def read(self, split):
        maze = Mock(stem="synthetic")
        maze.read_bytes.return_value = b"corridor"
        digest = hashlib.sha256(maze.read_bytes()).hexdigest()
        header = (f"pm-imitds-v2\nmap synthetic\nmap_sha256 {digest}\nn 5\nlabels p5\n"
                  f"solver simgame-v1\nH 100\nseed 0\ntraj_evaders P5\ntraj_starts {self.n}\n"
                  f"traj_heldout_starts 2\nsamples {len(self.rows)}\nend\n")
        stream = Mock()
        stream.open.return_value = io.BytesIO(header.encode() + self.rows.tobytes())
        with patch.object(data, "N", self.n):
            return data.read_samples(maze, None, split, path=stream)

    def test_training_drops_both_holdout_flags_and_rejects_wrong_schedule(self):
        self.assertEqual(data.RECORD.itemsize, 32)
        rows = self.read("train")
        expected = [i for i in range(24) if i not in (0, 10, 12, 22)]
        np.testing.assert_array_equal(rows["t"], expected)
        self.rows["heldout"][12] = 0
        with self.assertRaises(ValueError):
            self.read("train")

    def test_split_and_label_integrity(self):
        with self.assertRaises(ValueError):
            self.read("val")
        self.rows["heldout"] = 1
        self.assertEqual(len(self.read("val")), 24)
        with self.assertRaises(ValueError):
            self.read("train")
        self.rows["optimal"][0] = 1 << 11
        with self.assertRaises(ValueError):
            self.read("val")

    def test_training_data_requests_only_training_layouts_and_labels(self):
        graph = corridor()
        with patch.object(train, "layouts", return_value=[("maze", "starts")]) as layouts, \
             patch.object(train, "read_samples", return_value=self.read("train")) as read, \
             patch.object(train._engine, "Layout") as layout:
            layout.return_value.graph.return_value = graph.neighbors, graph.distance
            features, regrets = train.training_data()
        layouts.assert_called_once_with("train")
        read.assert_called_once_with("maze", "starts", "train")
        self.assertEqual(tuple(features.shape[:2]), (20, 16))
        self.assertEqual(tuple(regrets.shape), (20, 16))

    def test_example_encoder_rejects_oracle_layout_mismatch(self):
        rows = self.rows[:1].copy()
        rows["regret"][0, 0] = 0
        with self.assertRaisesRegex(ValueError, "action order"):
            next(train.examples(corridor(), rows))


if __name__ == "__main__":
    unittest.main()
