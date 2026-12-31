"""Check the evaluation design, shard packing and rerun isolation on small fixtures."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"python"))
try:
    import numpy as np
except ImportError:
    np = None
else:
    from controls_study import archive
    from scripts import controls_report as report


@unittest.skipIf(np is None, "requires NumPy")
class ArchiveTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        (self.out/"eval").mkdir()
        self.meta = dict(map="controls_maze_b_s7001", split="controls", evader="P5")
        self.key = "controls", "controls", "P5", self.meta["map"]
        self.roster = [f"controls/{a}/192/{s}" for a in ("hybrid", "qr") for s in range(10)]
        self.arrays = dict(models=np.array(self.roster), steps=np.full((20, 2), 100, np.uint8),
                           captured=np.zeros((20, 2), bool), forecast=np.full((20, 2), np.nan, np.float32),
                           g4=np.array([True, False]))
        self.arrays["forecast"][:10] = .5
        self.shard = self.out/"eval"/"controls-controls_maze_b_s7001-P5.npz"

    def plan(self):
        return {self.key: (2, self.roster)}

    def pack(self, **changes):
        values = self.arrays | changes
        np.savez(self.shard, meta=json.dumps(self.meta), **values)
        with mock.patch.object(report, "expected_blocks", side_effect=self.plan):
            archive.episodes(self.out, self.out)

    def load(self, extra=(), **changes):
        block = dict(suite="controls", **self.meta, starts=2, models=20)
        index = [block, *extra]
        values = {k: v.ravel() for k, v in self.arrays.items()} | changes
        np.savez(self.out/"episodes.npz", **({"index": json.dumps(index)} | values))
        with mock.patch.object(report, "expected_blocks", side_effect=self.plan):
            return report.Study(self.out)

    def test_protocol_grid_matches_recorded_sizes(self):
        plan = report.expected_blocks()
        self.assertEqual(len(plan), 198)
        self.assertEqual(sum(n*len(models) for n, models in plan.values()), 5232000)
        self.assertEqual(sum(n for n, _ in plan.values()), 28800)
        self.assertEqual(len(plan[self.key][1]), 300)
        self.assertEqual(plan[self.key][0], 100)
        self.assertNotIn("controls/qr/48/0", plan[("controls", "controls", "P3", self.key[-1])][1])
        self.assertIn("teacher/repeat/0/9", plan[self.key][1])

    def test_shard_roundtrip(self):
        self.pack()
        with mock.patch.object(report, "expected_blocks", side_effect=self.plan):
            study = report.Study(self.out)
        self.assertEqual(study.g4[self.key], .5)
        np.testing.assert_array_equal(study.rate[self.key[:3] + ("controls/qr/192",)], np.zeros((1, 10)))

    def test_incomplete_evaluation_does_not_publish(self):
        with self.assertRaisesRegex(ValueError, "Missing 198 evaluation blocks"):
            archive.archive(self.out)
        self.assertEqual(list(self.out.iterdir()), [self.out/"eval"])
        (self.out/"archive").mkdir()
        marker = self.out/"archive"/"episodes.npz"
        marker.write_bytes(b"preserved")
        with self.assertRaises(FileExistsError):
            archive.archive(self.out)
        self.assertEqual(marker.read_bytes(), b"preserved")

    def test_bad_raw_shards_never_get_packed(self):
        for key, array in self.arrays.items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.pack(**{key: array[:-1]})
            self.assertFalse((self.out/"episodes.npz").exists())
        self.shard.rename(self.shard.with_name("controls-wrong-P5.npz"))
        with mock.patch.object(report, "expected_blocks", side_effect=self.plan):
            with self.assertRaisesRegex(ValueError, "filename"):
                archive.episodes(self.out, self.out)

    def test_reject_missing_duplicate_and_wrong_block_identity(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.load(index="[]")
        block = dict(suite="controls", **self.meta, starts=2, models=20)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.load(extra=[block])
        for k, v in (("suite", "published"), ("split", "horizon"), ("evader", "P3"), ("map", "wrong"),
                     ("starts", 1), ("models", 19), ("starts", 2.0)):
            with self.subTest(key=k), self.assertRaises(ValueError):
                self.load(index=json.dumps([block | {k: v}]))

    def test_reject_bad_roster_and_array_lengths(self):
        for name in (self.roster[1], "controls/qr/192/10", "controls/hybrid/48/0", "teacher/greedy/0/0"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "roster"):
                self.load(models=np.array([name, *self.roster[1:]]))
        for key, a in self.arrays.items():
            for bad in (a.ravel()[:-1], np.append(a, a.flat[0])):
                with self.subTest(key=key, size=bad.size), self.assertRaises(ValueError):
                    self.load(**{key: bad})

    def test_reject_bad_episode_values(self):
        for key, i, val in (("steps", 0, 0), ("steps", 0, 99), ("steps", 0, 101),
                            ("forecast", 0, np.nan), ("forecast", 0, 1.01), ("forecast", -1, .5)):
            a = self.arrays[key].flatten()
            a[i] = val
            with self.subTest(key=key, i=i, val=val), self.assertRaises(ValueError):
                self.load(**{key: a})
        with self.assertRaisesRegex(ValueError, "types"):
            self.load(g4=np.array([0, 2]))

    def test_reject_incomplete_manifest_and_validation_curves(self):
        (self.out/"SHA256SUMS").write_text("")
        with self.assertRaisesRegex(ValueError, "Missing archive checksums"):
            report.verify(self.out)
        header, row, *_ = (report.DATA/"curves.csv").read_text().splitlines()
        for entries, error in (([row], "Incomplete"), ([row, row], "Duplicate")):
            (self.out/"curves.csv").write_text("\n".join([header, *entries]))
            with self.assertRaisesRegex(ValueError, error):
                report.validation_grid(self.out)

    def test_report_writes_only_when_requested_outside_results(self):
        rows = [dict(arm="hybrid", window="published_last_third", start=32, end=48, delta_pp=9.35)]
        path = self.out/"convergence.csv"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(report, "DATA", self.out), mock.patch.object(report, "verify"), \
                mock.patch.object(report, "Study"), mock.patch.object(report, "tables", return_value={"convergence": rows}):
            with self.assertRaises(SystemExit):
                report.main(["--dir", str(ROOT/"results/controls")])
            path.write_text(report.text(rows).replace("last_third", "last_quarter"))
            report.main([])
            self.assertIn("last_quarter", path.read_text())
            report.main(["--dir", str(self.out)])
            self.assertEqual(path.read_text(), report.text(rows))
            report.main(["--dir", str(self.out), "--check"])
            path.write_text(path.read_text().replace(",32,48", ",36,48"))
            with self.assertRaisesRegex(ValueError, "Stale"):
                report.main(["--dir", str(self.out), "--check"])


if __name__ == "__main__":
    unittest.main()
