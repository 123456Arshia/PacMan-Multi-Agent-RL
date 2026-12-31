"""The stacked GPU runner must reproduce the one-model-at-a-time reference runner.

Both share every random stream, so they may differ only by rounding. Rounding does decide
exact ties between moves, for example when swapping the pursuers changes nothing. The
strict tests therefore compare learners on equal data and collectors on tie-free scores.
Set FLEET_DEVICE=cuda or mps to run them on a GPU.
"""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import _arena
import _encode
import _fleet
from controls_study import evaluate, fleet, run
from controls_study.learner import ARMS, Agent, Replay, collect
from flow_study.run import ARCHIVE
from pursuit import phase2 as p
from pursuit.rl_train import potential

DEVICE = fleet.pick(os.environ.get("FLEET_DEVICE", "cpu"))


class SimulatorTests(unittest.TestCase):
    def test_lanes_reproduce_single_games(self):
        """Positions, features, potentials and outcomes under the same random moves."""
        (maze, starts), (other, second) = p.data.layouts("val")[:2]
        plan = [(maze, starts, "P5"), (other, second, "P5"), (maze, starts, "P5eta:0.25"),
                (maze, starts, "P3"), (other, second, "P1")]
        worlds = {m: _fleet.World(m) for m in (maze, other)}
        many = _fleet.Fleet(len(plan), 3)
        single, rows = [], []
        for i, (m, s, evader) in enumerate(plan):
            many.assign(i, worlds[m], worlds[m].starts(s), evader=evader)
            game = _arena.Arena(m, evader)
            single.append((game, _encode.Encoder(p.Graph(*p._engine.Layout(m).graph()))))
            rows.append(game.reset(s))
        rng = np.random.default_rng(5)
        buffer = np.empty((1000, 16, 43), np.float32)
        while many.rows:
            counts, slots, cells = many.layout()
            self.assertEqual(counts.tolist(), [len(r) for r in rows])
            joined = np.concatenate(rows)
            np.testing.assert_array_equal(slots, joined[:, 0])
            np.testing.assert_array_equal(cells, joined[:, 1:])
            phi = many.encode(buffer)
            x, legal, value = zip(*((*g.encode(r[:, 1:]), potential(g, r[:, 1:]))
                                    for (_, g), r in zip(single, rows) if len(r)))
            np.testing.assert_array_equal(buffer[:many.rows], np.concatenate(x))
            np.testing.assert_allclose(phi, np.concatenate(value), rtol=2e-7)
            legal = np.concatenate(legal)
            moves = np.where(legal, rng.random(legal.shape), -1).argmax(1).astype(np.int32)
            result, first = many.step(moves), 0
            for i, (game, _) in enumerate(single):
                n = len(rows[i])
                if n:
                    ids = rows[i][:, 0]
                    rows[i], won, lost = game.step(moves[first:first+n])
                    self.assertEqual(ids[result[first:first+n] == 1].tolist(), won)
                    self.assertEqual(ids[result[first:first+n] == 2].tolist(), lost)
                    first += n

    def test_bad_input_is_rejected(self):
        maze, starts = p.data.layouts("val")[0]
        world, lanes = _fleet.World(maze), _fleet.Fleet(1, 2)
        lanes.assign(0, world, world.starts(starts), 4)
        with self.assertRaises(ValueError):
            lanes.step(np.full(4, 16, np.int32))
        with self.assertRaises(ValueError):
            lanes.step(np.zeros(3, np.int32))
        with self.assertRaises(ValueError):
            lanes.restrict(np.array([5], np.int32))
        self.assertEqual(lanes.rows, 4)


class TrainingTests(unittest.TestCase):
    def test_batched_index_draws_equal_repeated_draws(self):
        a, b = np.random.default_rng([3, 712]), np.random.default_rng([3, 712])
        for n in (2560, 16384, 9999):
            np.testing.assert_array_equal(a.integers(0, n, size=(40, 128)),
                                          np.stack([b.integers(0, n, size=128) for _ in range(40)]))

    def updates(self, critic, arms):
        """The same minibatches and noise must give the same weights as learner.Agent."""
        runs = [(a, s) for a in arms for s in (0, 1)]
        teachers = {s: p.read_model(ARCHIVE, s, "gnn_il") for s in (0, 1)}
        stack = fleet.Stack(critic, runs, teachers, DEVICE)
        agents, noise = [], []
        for arm, seed in runs:
            torch.manual_seed(seed)
            agents.append(Agent(arm, teachers[seed]))
            noise.append(torch.get_rng_state())
        rng = np.random.default_rng(0)
        maze, starts = p.data.layouts("val")[0]
        world, lane = _fleet.World(maze), _fleet.Fleet(1, 2)
        lane.assign(0, world, world.starts(starts))
        pool = torch.from_numpy(np.empty((lane.rows, 16, 43), np.float32))
        lane.encode(pool.numpy())
        n = fleet.MINIBATCH
        for _ in range(3):
            source, times = stack.draw()
            for u in range(fleet.UPDATES):
                rows = lambda: torch.from_numpy(rng.integers(0, len(pool), (len(runs), n)))
                span = torch.from_numpy(rng.integers(1, 6, (len(runs), n)))
                remaining = torch.from_numpy(rng.integers(5, 101, (len(runs), n)))
                done = torch.from_numpy(rng.random((len(runs), n)) < .3)
                won = done & torch.from_numpy(rng.random((len(runs), n)) < .6)
                phi, phi_next = torch.from_numpy(rng.random((2, len(runs), n), np.float32)*.75)
                x, nxt, actions = pool[rows()], pool[rows()].clone(), torch.from_numpy(rng.integers(0, 16, (len(runs), n)))
                nxt[done] = 0
                actions = torch.where(torch.gather(x[..., 0], 2, actions[..., None])[..., 0] > 0, actions,
                                      x[..., 0].argmax(-1))
                new = stack.update(*(v.to(DEVICE) for v in (x, nxt, actions, remaining, span, done, won,
                                                            phi, phi_next)), source[u], times[u]).cpu()
                for i, agent in enumerate(agents):
                    torch.set_rng_state(noise[i])
                    old = agent.update((x[i], actions[i], nxt[i], remaining[i], span[i], done[i], won[i],
                                        won[i].float(), phi[i], phi_next[i]))
                    noise[i] = torch.get_rng_state()
                    self.assertAlmostEqual(new[i].item(), old.item(), delta=1e-4*max(1, abs(old.item())))
        for i, (run, agent) in enumerate(zip(runs, agents)):
            state = stack.state(i)
            self.assertEqual(set(state), set(agent.online.state_dict()))
            for key, value in agent.online.state_dict().items():
                self.assertLess((state[key]-value).abs().max().item(), 2e-3, (run, key))
            for key, value in agent.target.named_parameters():
                self.assertLess((stack.target[key][i].cpu()-value).abs().max().item(), 2e-3, (run, key))

    def test_hybrid_updates(self):
        self.updates("hybrid", ("hybrid", "hybrid_n5_kl", "hybrid_n5_fast"))

    def test_quantile_updates(self):
        self.updates("qr", ("qr", "qr_n5_kl"))

    def test_flow_updates(self):
        self.updates("flow", ("flow_n5", "flow_kl"))

    def test_collection_and_replay(self):
        """With scores that cannot tie, both collectors must store and sample the same rows."""
        weights = torch.randn(43, generator=torch.Generator().manual_seed(0))

        def score(x):
            # Coarse values plus an action index leave no tie to rounding.
            return torch.round((x.cpu()*weights).sum(-1)*4) + torch.arange(16)/32

        runs = [("qr", 0), ("qr_n5", 0), ("qr_n5", 1)]

        class Fixed:
            device = DEVICE

            def __init__(self):
                self.runs = runs

            @staticmethod
            def scores(x, counts):
                return score(x)

        memory, host, lanes = fleet.Memory(runs, DEVICE), fleet.Host(DEVICE), _fleet.Fleet(3, 2)
        olds = [Replay(nstep=ARMS[a].span) for a, _ in runs]
        streams = [np.random.default_rng([s, 712]) for _, s in runs]
        again = [np.random.default_rng([s, 712]) for _, s in runs]
        mazes = {s: run.schedule(s)[0] for s in (0, 1)}
        worlds = {s: _fleet.World(m) for s, m in mazes.items()}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"starts").mkdir()
            files = lambda s, i, b: run.start_file(out, mazes[s], s, i, b)
            for i in range(9):
                target = (i+1)*2560
                blocks, wins = fleet.collect(
                    Fixed(), memory, lanes, host,
                    lambda r, b: lanes.assign(r, worlds[runs[r][1]], worlds[runs[r][1]].starts(files(runs[r][1], i, b))),
                    .3, [np.random.default_rng([s, i, 151]) for _, s in runs], target, i)
                x, nxt, fields = memory.sample(streams, DEVICE)
                for r, ((arm, s), old) in enumerate(zip(runs, olds)):
                    engine, graph = run.environment(mazes[s])
                    rng, block, caught = np.random.default_rng([s, i, 151]), 0, 0
                    while old.total < target:
                        caught += collect(engine, graph, files(s, i, block), lambda v: score(v)[..., None],
                                          old, .3, rng, max_steps=target-old.total)
                        block += 1
                    self.assertEqual((blocks[r], wins[r]), (block, caught))
                    for u in range(fleet.UPDATES):
                        row = old.sample(again[r])
                        got = (memory.frames[x[u, r]], fields["actions"][u, r], memory.frames[nxt[u, r]],
                               *(fields[k][u, r] for k in ("remaining", "span", "done", "won")))
                        for a, b in zip(got, row[:7]):
                            np.testing.assert_array_equal(a.cpu().numpy(), b.numpy())
                        for a, b in ((fields["phi"], row[8]), (fields["phi_next"], row[9])):
                            np.testing.assert_allclose(a[u, r].cpu().numpy(), b.numpy(), rtol=2e-7)


class EvaluationTests(unittest.TestCase):
    NAMES = [f"horizon/{k}/48/0" for k in ("flow", "clock", "base", "horizon_il", "qr", "mask", "nstep")] + [
        "teacher/repeat/0/0", "teacher/greedy/0/1"]

    @classmethod
    def setUpClass(cls):
        cls.maze, cls.starts = p.data.layouts("val")[1]
        cls.world = _fleet.World(cls.maze)

    def test_stacked_scores_differ_by_rounding_only(self):
        lane, host = _fleet.Fleet(1, 2), fleet.Host(DEVICE)
        for name in self.NAMES:
            net, (panel,) = evaluate.model(name), fleet.panels([name], DEVICE)
            lane.assign(0, self.world, self.world.starts(self.starts), 60)
            for t in range(100):
                if not lane.rows:
                    break
                x, _ = host.encode(lane)
                left = (torch.full((len(x),), 100-t),) if panel.clocked else ()
                with torch.inference_mode():
                    old = net(x.cpu(), *left).squeeze(-1)
                    new = panel.act(panel.weights, x[None], *(v.to(DEVICE) for v in left))[0].cpu()
                self.assertLess((new-old).abs().max().item(), 1e-4, name)
                best = old.masked_fill(x[:, :, 0].cpu() <= 0, -torch.inf).argmax(1)
                lane.step(best.to(torch.int32).numpy())

    def test_play_matches_reference(self):
        """Every architecture, the repeat penalty and G4. Tied moves may resolve differently."""
        names, evader = self.NAMES, "P5eta:0.1"
        steps, won, forecast, g4 = fleet.play(
            fleet.panels(names, DEVICE), names, self.world, self.world.starts(self.starts), 100, evader,
            _fleet.Fleet(len(names)+1, 3), fleet.Host(DEVICE))
        game = _arena.Arena(self.maze, evader)
        graph = _encode.Encoder(p.Graph(*p._engine.Layout(self.maze).graph()))
        for i, name in enumerate(names):
            a, b, c = evaluate.play(game, graph, self.starts, 100, name)
            self.assertGreaterEqual((steps[i] == a).mean(), .9, name)
            self.assertLessEqual((won[i] != b).sum(), 5, name)
            np.testing.assert_allclose(forecast[i], c, atol=1e-4, err_msg=name)
        rows, wins = game.reset(self.starts), []
        while len(rows):
            rows, caught, _ = game.step(None)
            wins += caught
        self.assertEqual(np.flatnonzero(g4).tolist(), sorted(w for w in wins if w < 100))


if __name__ == "__main__":
    unittest.main()
