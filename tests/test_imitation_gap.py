"""Regression tests for the archived P5 comparison. No simulator or training required."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_imitation_gap as gap


class GapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tables = gap.analyze()
        cls.maps = tables["by_map.csv"]
        cls.runs = tables["by_seed.csv"]
        cls.summary = {r["policy"]: r for r in tables["summary.csv"]}

    def test_selected_models_and_reference_denominators(self):
        self.assertEqual(len(self.runs), 12)
        self.assertEqual(len(self.maps), 15 * (12 + 2))
        for key, wins, n in (("shared_plain", 153, 15000), ("shared_ego-dist", 1146, 15000),
                             ("joint_ego-dist", 1763, 15000), ("G4", 1318, 7500),
                             ("oracle", 7500, 7500)):
            r = self.summary[key]
            self.assertEqual((r["captures"], r["episodes"]), (wins, n))
        self.assertIsNone(self.summary["G4"]["seed_capture_sd"])
        self.assertIsNone(self.summary["oracle"]["nonoptimal_per_timeout_min"])

    def test_map_and_seed_comparisons(self):
        key = "shared_ego-dist"
        r = self.summary[key]
        self.assertAlmostEqual(r["fixed_rate"], 79440 / 120000)
        self.assertAlmostEqual(r["play_rate"], 799181 / 1441435)
        self.assertAlmostEqual(r["seed_capture_sd"], (0.086 - 0.0668) / 2**0.5)
        self.assertEqual([r[f"maps_{k}_g4"] for k in ("above", "tied", "below")], [5, 2, 8])
        self.assertEqual([s["captures"] for s in self.runs if s["policy"] == key], [501, 645])
        layout = [s for s in self.maps if s["policy"] == key and s["map"] == "open_nb_s3001"]
        self.assertEqual([s["captures"] for s in layout], [87, 208])
        self.assertEqual([s["fixed_valid"] for s in layout], [3286, 3262])

    def test_bounds_and_aggregation(self):
        # 100 timeout steps, 20 successful steps and 75 optimal decisions.
        self.assertEqual(gap.timeout_bounds(120, 75, 1), (25, 45))
        self.assertEqual(gap.timeout_bounds(100, 60, 1), (40, 40))
        self.assertEqual(gap.timeout_bounds(40, 20, 0), (0, 0))
        self.assertEqual(gap.timeout_bounds(120, 10, 1), (90, 100))
        r = self.summary["shared_ego-dist"]
        self.assertAlmostEqual(r["nonoptimal_per_timeout_min"], 586219 / 13854)
        self.assertAlmostEqual(r["nonoptimal_per_timeout_max"], 642254 / 13854)

    def test_partial_monitoring_cannot_be_used_for_bounds(self):
        row = dict(opponent="P5", map="example", episodes=500, captures=0, timeouts=500,
                   onpolicy_steps=50000, onpolicy_forced=49999, onpolicy_valid=100, rmst=100)
        with patch.object(gap, "selected_rows", return_value=[row]):
            with self.assertRaisesRegex(ValueError, "incomplete monitoring"):
                list(gap.policy_rows("G4", None, {"example"}))


if __name__ == "__main__":
    unittest.main()
