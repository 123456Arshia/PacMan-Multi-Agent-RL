"""Synthetic-only tests for the return scoring script."""
import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import flow_forecasts as flow


class Scores(unittest.TestCase):
    def test_crps_includes_self_pairs_and_point_limit(self):
        r = flow.score([0, 1]*8, 1)
        self.assertEqual(r["empirical_crps"], 0.25)
        self.assertEqual(r["point_mae"], 0.5)
        self.assertEqual(r["mean_spread"], 0.5)
        self.assertEqual(r["mean_variance"], 0.25)
        point = flow.score([0.75]*16, 0)
        self.assertEqual(point["empirical_crps"], point["point_mae"])
        self.assertEqual(point["mean_spread"], 0)

    def test_unsorted_empirical_distribution_without_clipping(self):
        z = [1.5, -0.25, 1, 0, 0.1, 0.65, 0.8, 0.9]*2
        y = 0.6
        r = flow.score(z, y)
        brute = sum(abs(v-y) for v in z)/16 - sum(abs(a-b) for a in z for b in z)/512
        self.assertAlmostEqual(r["empirical_crps"], brute)
        self.assertEqual(r["outside_unit_fraction"], 0.25)
        for k in ("below_zero_fraction", "above_one_fraction", "positive_gap_fraction"):
            self.assertEqual(r[k], 0.125)
        self.assertEqual(r["coverage_10_90"], 1)
        self.assertAlmostEqual(r["width_10_90"], 1.375)
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                flow.score([bad] + z[1:], y)

    def test_inclusive_linear_interval(self):
        z = [i/16 for i in range(16)]
        for y in (1.5/16, 13.5/16):
            self.assertEqual(flow.score(z, y)["coverage_10_90"], 1)
        for y in (1/16, 14/16):
            self.assertEqual(flow.score(z, y)["coverage_10_90"], 0)


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        for attr, value in (("maps", lambda: {"fixture"}), ("SEEDS", 1), ("STARTS", 2)):
            p = patch.object(flow, attr, value)
            p.start()
            self.addCleanup(p.stop)
        self.episodes = [flow.KEY + ("captured", "steps", "optimal")]
        self.forecasts = [flow.KEY + flow.PARTICLES]
        for policy, win_step, pred in zip(flow.POLICIES, [2, 100], [1.0, 0.5]):
            key = ("fixture", 0, policy)
            self.episodes.extend([key + (0, 1, win_step, 1), key + (1, 0, 100, 0)])
            self.forecasts.extend([key + (1,) + (0,)*16, key + (0,) + (pred,)*16])
        self.write()

    def write(self):
        for name, rows in (("test_episodes", self.episodes), ("forecasts", self.forecasts)):
            with (self.directory / f"{name}.csv").open("w", newline="") as f:
                csv.writer(f).writerows(rows)

    def test_paired_order_discount_timeout_and_check(self):
        a, b = flow.analyze(self.directory)
        self.assertEqual(a["episodes"], 2)
        self.assertAlmostEqual(a["predicted_mean"], 0.5)
        self.assertAlmostEqual(a["observed_mean"], 0.99/2)
        self.assertAlmostEqual(a["point_mae"], 0.005)
        self.assertAlmostEqual(a["rmse"], math.sqrt(0.01**2/2))
        self.assertAlmostEqual(a["coverage_10_90"], 0.5)
        self.assertAlmostEqual(b["observed_mean"], 0.99**99/2)
        self.assertAlmostEqual(b["point_mae_minus_crps"], 0)
        self.assertEqual(flow.report(self.directory), flow.report(self.directory, check=True))
        file = self.directory / "forecasts_summary.csv"
        file.write_text("stale")
        with self.assertRaisesRegex(ValueError, "Stale"):
            flow.report(self.directory, check=True)
        self.assertEqual(file.read_text(), "stale")

    def test_missing_and_duplicate_rows(self):
        for rows in (self.forecasts, self.episodes):
            last = rows.pop()
            self.write()
            with self.assertRaisesRegex(ValueError, "Missing|Incomplete"):
                flow.analyze(self.directory)
            rows.append(rows[1])
            self.write()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                flow.analyze(self.directory)
            rows[-1] = last

    def test_bad_episode_or_forecast(self):
        for rows, idx, field, value in [
            (self.episodes, 2, 5, 99), (self.episodes, 1, 4, 2), (self.episodes, 1, 5, 101),
            (self.episodes, 1, 1, 1), (self.forecasts, 1, 0, "other"),
            (self.forecasts, 1, 2, "other"), (self.forecasts, 1, 3, 2),
            (self.forecasts, 0, -1, "z14"), (self.forecasts, 1, -1, "nan"),
        ]:
            with self.subTest(row=idx, column=field, value=value):
                original = rows[idx]
                rows[idx] = list(original)
                rows[idx][field] = value
                self.write()
                with self.assertRaises(ValueError):
                    flow.analyze(self.directory)
                rows[idx] = original


if __name__ == "__main__":
    unittest.main()
