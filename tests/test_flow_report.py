"""Use synthetic flow outcomes to exercise the paired report without model training."""
import csv
import sys
from pathlib import Path
from statistics import stdev
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import flow_report as flow


class FlowReport(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.g4 = self.out / "test_g4.csv"
        self.raw = self.out / "test_episodes.csv"
        self.g4.write_bytes((flow.ARCHIVE / "test_g4.csv").read_bytes())
        self.raw.write_text("map,policy,seed,start_id,captured,steps,optimal,initial_T,"
                            "first_error,revisits,switches\n")

    def sign(self):
        (self.out / "SHA256SUMS").write_text("".join(
            f"{flow.digest(self.out / name)}  {name}\n" for name in flow.RAW))

    def test_paired_counts_seed_sd_family_rates_and_replay(self):
        # The two synthetic policies win on disjoint starts. Their rows are in opposite orders.
        _, times = flow.p2.references(flow.MAPS)
        with self.raw.open("a", newline="") as f:
            writer = csv.writer(f)
            for name in flow.FLOWS:
                for seed in flow.p2.SEEDS:
                    keys = list(times)
                    if name == "gnn_warm_flow":
                        keys.reverse()
                    for m, i in keys:
                        win = i < 40 if name == "gnn_flow" else 100 <= i < 100 + seed*10
                        writer.writerow((m, name, seed, i, int(win), 10 if win else 100, 9,
                                         times[m, i], 10, 0, 0))
        self.sign()
        tables = flow.report(self.out)
        summary = {r["policy"]: r for r in tables["summary"]}
        self.assertEqual((summary["G4"]["captures"], summary["G4"]["episodes"]), (492, 2400))
        self.assertEqual(summary["gnn_il"]["captures"], 15910)
        self.assertEqual(summary["gnn_flow"]["capture_pct"], 20.)
        self.assertEqual(summary["gnn_warm_flow"]["capture_pct"], 22.5)
        self.assertAlmostEqual(summary["gnn_warm_flow"]["seed_sd_pp"], 5*stdev(range(10)))
        self.assertEqual(len(tables["by_map"]), 8*12)
        self.assertEqual(len(tables["by_seed"]), 7*10)
        self.assertEqual(len(tables["by_map_seed"]), 7*10*12)
        for r in tables["by_map_seed"]:
            self.assertEqual(r["episodes"], 200)
            if r["policy"] == "gnn_warm_flow":
                self.assertEqual(r["captures"], 10*r["seed"])
        self.assertEqual(len(tables["by_family"]), 8*3)
        self.assertEqual(len(tables["paired"]), 7)
        self.assertEqual(len(tables["paired_by_seed"]), 70)
        for r in tables["by_family"]:
            self.assertEqual(r["episodes"], 800 if r["policy"] == "G4" else 8000)
        rows = {(r["policy"], r["reference"]): r for r in tables["paired"]}
        change = rows["gnn_warm_flow", "gnn_flow"]
        self.assertEqual((change["gained"], change["lost"]), (5400, 4800))
        self.assertEqual(change["delta_pp"], 2.5)
        self.assertAlmostEqual(change["delta_sd_pp"], 5*stdev(range(10)))
        self.assertAlmostEqual(change["seed_ci95_low_pp"],
                               2.5 - 2.2621571628540993*5*stdev(range(10))/(10**.5))
        self.assertAlmostEqual(change["seed_ci95_low_pp"] + change["seed_ci95_high_pp"], 5.)
        self.assertEqual((change["seeds_ahead"], change["seeds_tied"], change["maps_ahead"]),
                         (5, 1, 12))
        for (name, ref), pair in rows.items():
            self.assertEqual(pair["gained"] - pair["lost"],
                             summary[name]["captures"] - summary[ref]["captures"])
        with patch.object(flow, "analyze", return_value=tables):
            flow.report(self.out, check=True)
            (self.out / "paired.csv").write_text("stale")
            with self.assertRaisesRegex(ValueError, "Stale report"):
                flow.report(self.out, check=True)
            self.assertEqual((self.out / "paired.csv").read_text(), "stale")

    def test_hash_mismatch_and_missing_hash(self):
        self.sign()
        self.raw.write_text("changed")
        with self.assertRaisesRegex(ValueError, "invalid SHA-256"):
            flow.report(self.out)
        (self.out / "SHA256SUMS").write_text("")
        with self.assertRaisesRegex(ValueError, "Missing"):
            flow.report(self.out)

    def test_changed_g4_steps(self):
        lines = self.g4.read_text().splitlines()
        col = lines[0].split(",").index("steps")
        fields = lines[1].split(",")
        fields[col] = str(int(fields[col])+1)
        lines[1] = ",".join(fields)
        self.g4.write_text("\n".join(lines)+"\n")
        self.sign()
        with self.assertRaisesRegex(ValueError, "G4 capture or step counts"):
            flow.report(self.out)

    def test_incomplete_or_unpaired_episodes(self):
        self.sign()
        with self.assertRaisesRegex(ValueError, "Incomplete episodes"):
            flow.report(self.out)
        with self.raw.open("a") as f:
            f.write("maze_b_s4001,gnn_flow,0,0,1,10,9,1,10,0,0\n")
        self.sign()
        with self.assertRaisesRegex(ValueError, "Inconsistent episode"):
            flow.report(self.out)
        self.assertFalse((self.out / "REPORT.md").exists())


if __name__ == "__main__":
    unittest.main()
