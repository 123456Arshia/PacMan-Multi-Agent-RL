"""Behavioral tests for the two-by-five phase 2 experiment."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch

from pursuit import phase2 as p
from pursuit import phase2_report as stats


class MatchedDesign(unittest.TestCase):
    def test_teacher_reuse_records_input_fixes_and_rejects_other_changes(self):
        from unittest.mock import patch
        from flow_study import run

        current = run.signature(smoke=False)["source"]
        for path in ("src/sim/game.cpp", "src/sim/startset.cpp", "results/source_revisions.json"):
            self.assertEqual(current[path], p.digest(p.ROOT / path))
        changed = p.signature(False)
        changed["source"]["src/sim/game.cpp"] = "a" * 64
        with patch.object(p, "signature", return_value=changed):
            with self.assertRaisesRegex(ValueError, "Phase 2 source changed"):
                run.signature(smoke=False)

    def test_paired_schedule_and_study(self):
        self.assertEqual(p.POLICIES, stats.POLICIES)
        self.assertEqual(p.SEEDS, tuple(range(10)))
        train = set(m for m, _ in p.data.layouts("train"))
        for seed in p.SEEDS:
            order = p.schedule(seed)
            self.assertEqual(p.schedule(seed), order)
            self.assertEqual(len(order), 48)
            self.assertEqual(set(order[:24]), train)
            self.assertEqual(set(order[24:]), train)
        self.assertEqual(p.BATCHES*p.TRANSITIONS, 122880)
        self.assertEqual(len(p.test_layouts(False)), 12)
        self.assertTrue(set(m for m,_ in p.test_layouts(False)).isdisjoint(train))

    def test_crossed_initialization(self):
        torch.manual_seed(42)
        x = torch.rand(3,16,43)
        x[:,2:6] = 0
        for prefix, teacher in (("", p.network(43)), ("gnn_", p.GNNImitation())):
            saved = {k:v.clone() for k,v in teacher.state_dict().items()}
            for suffix, n in (("dqn", 1), ("qr",16)):
                torch.manual_seed(10)
                baseline = p.Learner(prefix+suffix)
                torch.manual_seed(10)
                warm = p.Learner(prefix+"warm_"+suffix, teacher)
                with self.assertRaises(ValueError):
                    p.Learner(prefix+"warm_"+suffix)
                with self.assertRaises(ValueError):
                    p.Learner(prefix+suffix, teacher)
                self.assertEqual(warm.online.count,n)
                for a,b in zip(warm.online.value.parameters(), baseline.online.value.parameters()):
                    torch.testing.assert_close(a,b,atol=0,rtol=0)
                expected = teacher(x).squeeze(-1).masked_fill(x[...,0] == 0,-torch.inf)
                score = warm.online(x).squeeze(-1).masked_fill(x[...,0] == 0,-torch.inf)
                self.assertTrue(torch.equal(expected.argmax(1), score.argmax(1)))
                warm.update(x,torch.zeros(3,dtype=torch.long), x, torch.ones(3),
                            torch.ones(3,dtype=torch.bool))
                for k,v in teacher.state_dict().items():
                    torch.testing.assert_close(saved[k],v,atol=0,rtol=0)

    def test_partial_last_batch_keeps_successors(self):
        # Use an original training layout. All initial pursuer distances are at least 8.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/"starts").mkdir()
            maze = p.schedule(1)[0]
            starts = p.start_batch(maze, 1, 0, phase2_dir=path)
            engine, graph = p.environment(maze)
            replay = p.Replay(64)
            n = p.collect(engine, graph, starts, p.network(43), replay, .3,
                          np.random.default_rng(0), max_steps=35)
            self.assertEqual((n,replay.total),(0,35))
            self.assertFalse(replay.done[:35].any())
            np.testing.assert_array_equal(replay.nxt[:3],replay.x[32:35])
            self.assertTrue((replay.nxt[:35,:,0] > 0).any(axis=1).all())


if __name__ == "__main__":
    unittest.main()
