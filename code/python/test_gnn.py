"""Graph structure, symmetry, masking and initialization checks for pursuit."""
import unittest

import torch

from pursuit.gnn import GNNImitation, GNNJointQ
from pursuit.policy import objective
from pursuit.rl import legal_mask, quantile_loss, targets


def inputs():
    x = torch.zeros(4, 16, 43)
    x[0, [0, 1, 4, 5]] = torch.rand(4, 43) + .1
    x[1] = torch.rand(16, 43) + .1
    x[2, 7] = 1  # isolated joint action
    return x  # row 3 is terminal padding


class GraphTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_legal_graph(self):
        model = GNNImitation()
        adj = model.neighbors(legal_mask(inputs()))
        self.assertEqual(adj.shape, (4, 16, 16))
        self.assertEqual(torch.nonzero(adj[0, 0]).flatten().tolist(), [1, 4])
        self.assertEqual(torch.nonzero(adj[1, 5]).flatten().tolist(), [1, 4, 6, 7, 9, 13])
        torch.testing.assert_close(adj[0, 0, [1, 4]], torch.tensor([.5, .5]))
        torch.testing.assert_close(adj[1].sum(-1), torch.ones(16))
        self.assertFalse(adj[:, torch.arange(16), torch.arange(16)].any())
        self.assertFalse(adj[0, 2].any() or adj[0, :, 2].any())
        self.assertFalse(adj[2:].any())

    def test_two_hop_influence(self):
        # Route feature 1 only through neighbors at each layer. Nodes 0 and
        # 5 differ in both moves, so 5 can affect 0 via 1 or 4 in two hops.
        model = GNNImitation()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.layers[0].weight[0, 43 + 1] = 1
            model.layers[1].weight[0, 32] = 1
            model.layers[2].weight[0, 0] = 1
        x = inputs()[:1]
        x[..., 1] = 0
        x[0, 5, 1] = 2
        self.assertGreater(model(x)[0, 0, 0].item(), 0)
        x[0, [1, 4]] = 0  # both paths removed
        self.assertEqual(model(x)[0, 0, 0].item(), 0)

    def test_swap_mask_and_terminal(self):
        x = inputs()
        perm = torch.arange(16).reshape(4, 4).T.reshape(-1)
        dirty = x.clone()
        dirty[..., 1:][~legal_mask(x)] = 999
        for model in (GNNImitation(), GNNJointQ(1), GNNJointQ(16)):
            fn = model.distribution if isinstance(model, GNNJointQ) else model
            y = fn(x)
            self.assertTrue(y.isfinite().all())
            torch.testing.assert_close(y, fn(dirty))
            torch.testing.assert_close(y[:, perm], fn(x[:, perm]))
            self.assertEqual(model(x).shape, (4, 16, 1))
            if isinstance(model, GNNJointQ):
                self.assertEqual(y.shape, (4, 16, model.count))
                torch.testing.assert_close(y.mean(-1, keepdim=True), model(x))
                torch.testing.assert_close(y[2, 7], model.value(x[2, 7]))
                result = targets(model, model, x[3:], torch.tensor([.7]), torch.tensor([True]))
                torch.testing.assert_close(result, torch.full((1, model.count), .7))

    def test_warm_start(self):
        x = inputs()[:3]
        teacher = GNNImitation()
        logits = teacher(x).squeeze(-1)
        legal = legal_mask(x)
        preferred = logits.masked_fill(~legal, -torch.inf).argmax(1)
        centered = logits - logits.sum(1, keepdim=True) / legal.sum(1, keepdim=True)
        for count in (1, 16):
            torch.manual_seed(7)
            cold = GNNJointQ(count)
            torch.manual_seed(7)
            warm = GNNJointQ(count, teacher)
            torch.testing.assert_close(warm.value.state_dict(), cold.value.state_dict())
            predicted = warm.distribution(x)
            baseline = warm.value(x.sum(1) / legal.sum(1, keepdim=True))
            expected = baseline[:, None] + .025 * centered[..., None]
            torch.testing.assert_close(predicted[legal], expected[legal])
            choices = warm(x).squeeze(-1).masked_fill(~legal, -torch.inf).argmax(1)
            self.assertTrue(torch.equal(preferred, choices))
            self.assertNotEqual(teacher.layers[0].weight.data_ptr(),
                                warm.advantage.layers[0].weight.data_ptr())
            loaded = GNNJointQ(count)
            loaded.load_state_dict(warm.state_dict())
            torch.testing.assert_close(predicted, loaded.distribution(x))
        with self.assertRaises(ValueError):
            GNNJointQ(2)

    def test_both_message_layers_learn(self):
        x = inputs()[:2]
        teacher = GNNImitation()
        regret = torch.ones_like(x[..., 0]).masked_fill(~legal_mask(x), 255)
        regret[:, 0] = 0
        objective(teacher(x).squeeze(-1), regret).backward()
        agent = GNNJointQ(16, teacher)
        predicted = agent.distribution(x)[:, 0]
        quantile_loss(predicted, torch.ones_like(predicted)).backward()
        for model in (teacher, agent.advantage):
            for layer in model.layers[:2]:
                grad = layer.weight.grad
                self.assertTrue(grad.isfinite().all())
                self.assertGreater(grad[:, layer.in_features // 2:].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
