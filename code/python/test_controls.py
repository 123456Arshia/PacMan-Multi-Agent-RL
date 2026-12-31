"""Checks for the matched-controls learner, replay and evader binding."""
import csv
import unittest

import numpy as np
import torch

from controls_study.learner import ARMS, Agent, Replay, collect, network, shaped_targets
from controls_study.run import epsilon, rollout, schedule
from flow_study.model import FlowQ, bellman_samples
from horizon_study.learner import components
from pursuit import phase2 as p
from pursuit.gnn import GNNImitation, GNNJointQ
from pursuit.rl import GAMMA, targets
from pursuit.rl_train import collect as old_collect, potential

import _arena
import _encode


def batch(n=24, seed=0):
    torch.manual_seed(seed)
    x = torch.rand(n, 16, 43) + .1
    x[:, :2] = 0
    nxt = x.flip(0).clone()
    done = torch.arange(n) % 4 == 0
    won = torch.arange(n) % 8 == 0
    nxt[done] = 0
    phi, phi_next = torch.rand(n)*.75, torch.rand(n)*.75
    return x, nxt, done, won, phi, phi_next


class TargetTests(unittest.TestCase):
    def test_design_is_a_full_factorial(self):
        grid = {(a.critic, a.span, a.teacher) for a in ARMS.values() if a.refresh == 100}
        self.assertEqual(len(grid), 12)
        self.assertEqual(len(ARMS), 14)

    def test_one_step_targets_match_the_published_controls(self):
        x, nxt, done, won, phi, phi_next = batch()
        reward = won.float() - phi + (GAMMA*phi_next).masked_fill(done, 0.)
        span = torch.ones(len(x), dtype=torch.long)
        for cls, old in ((lambda: GNNJointQ(16, GNNImitation()), targets),
                         (lambda: FlowQ(GNNImitation()), bellman_samples)):
            online, target = cls(), cls()
            new = shaped_targets(online, target, nxt, span, done, won, phi, phi_next)
            self.assertTrue(torch.allclose(new, old(online, target, nxt, reward, done), atol=1e-6))

    def test_shaped_span_return_telescopes(self):
        rng = np.random.default_rng(3)
        phi = rng.random(6)
        for m in range(1, 6):
            for terminal, won in ((True, True), (True, False), (False, False)):
                rewards = [GAMMA*phi[i+1]-phi[i] for i in range(m)]
                if terminal:
                    rewards[-1] = float(won) - phi[m-1]
                direct = sum(GAMMA**i*r for i, r in enumerate(rewards))
                closed = GAMMA**(m-1)*won - phi[0] + (0 if terminal else GAMMA**m*phi[m])
                self.assertAlmostEqual(direct, closed, places=12)

    def test_teacher_penalty_ignores_a_state_potential(self):
        from horizon_study.model import _imitation
        x, *_ = batch()
        teacher = GNNImitation()
        scores = torch.randn(len(x), 16)
        shift = torch.rand(len(x), 1)
        self.assertTrue(torch.allclose(_imitation(teacher, x, scores),
                                       _imitation(teacher, x, scores-shift), atol=1e-4))

    def test_every_arm_updates_and_keeps_its_refresh_schedule(self):
        x, nxt, done, won, phi, phi_next = batch()
        n = len(x)
        for name, arm in ARMS.items():
            torch.manual_seed(1)
            teacher = GNNImitation()
            agent = Agent(name, teacher)
            frozen = [t.clone() for t in teacher.parameters()]
            data = (x, torch.full((n,), 5), nxt, torch.full((n,), 50), torch.ones(n, dtype=torch.long),
                    done, won, won.float(), phi, phi_next)
            agent.updates = arm.refresh - 2
            agent.update(data)
            same = [torch.equal(a, b) for a, b in zip(agent.online.parameters(), agent.target.parameters())]
            self.assertFalse(all(same), name)
            self.assertTrue(torch.isfinite(agent.update(data)))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(
                agent.online.parameters(), agent.target.parameters())), name)
            self.assertEqual(agent.teacher is not None, arm.teacher)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(teacher.parameters(), frozen)))


class ReplayTests(unittest.TestCase):
    def test_potentials_follow_each_span_through_the_ring(self):
        for capacity in (64, 9):
            replay = Replay(capacity, nstep=5)
            lengths = [7, 3, 12]
            rows = sorted((t, e) for e, length in enumerate(lengths) for t in range(length))
            steps, slots = map(np.array, zip(*rows))
            n = len(rows)
            last = np.array([t == lengths[e]-1 for t, e in rows])
            phi = (slots*100 + steps).astype(np.float32)
            nxt_phi = np.where(last, 0, phi+1).astype(np.float32)
            x = np.zeros((n, 16, 43), np.float32)
            for _ in range(2):
                replay.insert(x, np.arange(n), x, slots, steps, last, last, phi, nxt_phi)
            size = min(replay.total, capacity)
            for i in range(size):
                j = replay.action[i]
                t, e = rows[j]
                span = min(5, lengths[e]-t)
                self.assertEqual(replay.span[i], span)
                self.assertEqual(replay.phi[i], e*100+t)
                self.assertEqual(replay.phi_next[i], 0 if t+span == lengths[e] else e*100+t+span)


class SimulatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maze, cls.starts = p.data.layouts("val")[0]
        cls.teacher = p.read_model(p.ROOT/"results/phase2", 0, "gnn_il")

    def test_schedule_extends_the_published_run(self):
        for seed in (0, 7):
            self.assertEqual(schedule(seed)[:48], p.schedule(seed))
            self.assertEqual(len(schedule(seed)), 192)
        self.assertEqual(epsilon(0), .35)
        self.assertEqual({epsilon(i) for i in range(48, 192)}, {.03})

    def test_collectors_agree(self):
        """Same trajectories, and the same one-step rewards, as both published collectors."""
        maze = p.schedule(0)[0]
        engine, graph = p.environment(maze)
        starts = sorted((p.ROOT/"results/horizon/starts").glob(f"phase2-{maze.stem}-seed0-batch0-block0.txt"))[0]
        torch.manual_seed(0)
        model = GNNJointQ(16, self.teacher)
        new, old = Replay(4096), p.Replay(4096)
        a = collect(engine, graph, starts, model, new, .3, np.random.default_rng(1), max_steps=1500)
        b = old_collect(engine, graph, starts, model, old, .3, np.random.default_rng(1), max_steps=1500)
        self.assertEqual((a, new.total), (b, old.total))
        n = new.total
        for key in ("x", "action", "nxt", "done"):
            np.testing.assert_array_equal(getattr(new, key)[:n], getattr(old, key)[:n])
        reward = new.won[:n] - new.phi[:n] + np.where(new.done[:n], 0, GAMMA*new.phi_next[:n])
        np.testing.assert_allclose(reward, old.reward[:n], atol=1e-6)

    def test_arena_reproduces_the_archived_engine(self):
        old, new = p._engine.Layout(self.maze), _arena.Arena(self.maze, "P5")
        self.assertEqual(p.g4_run(old, self.starts), p.g4_run(new, self.starts))
        graph = p.Graph(*old.graph())
        model = network("qr", self.teacher)
        for x, y in zip(rollout(old, graph, self.starts, model), rollout(new, graph, self.starts, model)):
            np.testing.assert_array_equal(x, y)

    def test_compiled_features_are_bitwise_identical(self):
        rng = np.random.default_rng(0)
        for maze, _ in p.data.layouts("val"):
            graph = p.Graph(*p._engine.Layout(maze).graph())
            n = len(graph.neighbors)
            near = rng.integers(0, n, 400)
            beside = np.array([rng.choice(r[r >= 0]) for r in graph.neighbors[near]])
            pos = np.concatenate((rng.integers(0, n, (1500, 3)),
                                  np.column_stack((near, beside, rng.integers(0, n, 400))),
                                  np.column_stack((near, rng.integers(0, n, 400), beside)))).astype(np.int32)
            pos = pos[(pos[:, 0] != pos[:, 1]) & (pos[:, 0] != pos[:, 2])]
            for a, b in zip(graph.encode(pos), _encode.Encoder(graph).encode(pos)):
                np.testing.assert_array_equal(a, b)

    def test_arena_evaders(self):
        with self.assertRaises(Exception):
            _arena.Arena(self.maze, "P9")
        rates = {e: p.g4_run(_arena.Arena(self.maze, e), self.starts)[0] for e in ("P1", "P5", "P5eta:0.1", "P5eta:0")}
        self.assertEqual(rates["P5"], rates["P5eta:0"])
        self.assertGreater(rates["P5eta:0.1"], rates["P5"])


if __name__ == "__main__":
    unittest.main()
