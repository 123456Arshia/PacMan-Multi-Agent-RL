"""Synthetic checks for the hybrid comparison. No simulator or model files."""
import csv
import hashlib
from pathlib import Path
import sys
from statistics import stdev
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hybrid_report as study


class Scores(unittest.TestCase):
    def test_weighted_crps_against_direct_expectation(self):
        probabilities = [0.25, 0.50] + [0.] * 98 + [0.25]
        atoms = [(0., .25), (1., .5), (.99**99, .25)]
        observed = .99**31
        expected = sum(w*abs(x-observed) for x, w in atoms)
        expected -= .5 * sum(v*w*abs(x-y) for x, w in atoms for y, v in atoms)
        result = study.score(study.HYBRID, probabilities, observed)
        self.assertAlmostEqual(result["crps"], expected)
        self.assertAlmostEqual(result["predicted_mean"], .5 + .25 * .99**99)
        self.assertEqual(result["outside_unit_fraction"], 0.)
        self.assertEqual(result["positive_gap_fraction"], 0.)

    def test_particles_and_support_boundaries(self):
        z = [-.1, 1.1, .99**99, .001, 1., 0., .5, .75] * 2
        expected = sum(abs(x-1.) for x in z)/16 - sum(abs(x-y) for x in z for y in z)/512
        for name in (study.QR, study.FLOW):
            result = study.score(name, z, 1.)
            self.assertAlmostEqual(result["crps"], expected)
            self.assertAlmostEqual(result["point_mae"], abs(sum(z)/16 - 1.))
            self.assertEqual(result["outside_unit_fraction"], .25)
            self.assertEqual(result["positive_gap_fraction"], .125)

    def test_probability_roundoff_and_invalid_inputs(self):
        result = study.score(study.HYBRID, [1.-1e-7] + [0.]*100, 1.)
        self.assertEqual(result["crps"], 1.)
        for name, z in ((study.HYBRID, [0.]*101), (study.HYBRID, [1., .1, -.1] + [0.]*98),
                        (study.HYBRID, [float("nan")]*101), (study.QR, [0.]*15),
                        (study.FLOW, [float("inf")]*16)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                study.score(name, z, 0.)


def sign(folder, base, files):
    (folder / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(base)}\n" for p in files))


class SyntheticStudy(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        mocked = patch.object(study, "ROOT", root)
        mocked.start()
        self.addCleanup(mocked.stop)
        self.out = root / "results/hybrid"
        self.out.mkdir(parents=True)
        self.split = root / "maps/hybrid"
        for sub in ("oracle", "test", "starts"):
            (self.split / sub).mkdir(parents=True)
        self.names = [f"{f}_{i}" for f in study.FAMILIES for i in range(4)]
        meta = ["map,family,border,decision"]
        index = []
        g4 = ["map,captures,episodes,steps"]
        for i, m in enumerate(self.names):
            meta.append(f"{m},{m.split('_')[0]},{'yes' if i%2 else 'no'},keep")
            index.append(f"maps/hybrid/test/{m}.txt maps/hybrid/starts/{m}_test.txt P5")
            g4.append(f"{m},40,200,17000")
            (self.split / "test" / f"{m}.txt").write_text("synthetic")
            (self.split / "starts" / f"{m}_test.txt").write_text("synthetic")
            (self.split / "oracle" / f"{m}.csv").write_text("map,labels,opponent,start_id,T_start\n"
                + "".join(f"{m},p5,P5,{j},30\n" for j in range(200)))
        (self.split / "STATS.csv").write_text("\n".join(meta))
        (self.split / "test_set.txt").write_text("\n".join(index))
        sign(self.split, root, [p for p in self.split.rglob("*") if p.is_file()])
        (self.out / "test_g4.csv").write_text("\n".join(g4))
        self.forecasts = self.out / "forecasts.csv"
        self.header = ",".join(study.KEYS + study.Z) + "\n"
        self.forecasts.write_text(self.header)
        self.episodes = self.out / "test_episodes.csv"
        self.episodes.write_text("map,seed,policy,start_id,captured,steps,optimal,initial_T,"
                                 "first_error,revisits,switches\n")

    def sign(self):
        sign(self.out, self.out, [self.out / name for name in study.RAW])

    def test_full_coverage_pairing_and_forecasts(self):
        # Outcomes and forecasts are intentionally written in opposite start order.
        with self.episodes.open("a") as raw, self.forecasts.open("a") as predicted:
            for name in study.POLICIES:
                for seed in study.p2.SEEDS:
                    for m in self.names:
                        block = []
                        for i in range(200):
                            win = (i < 10*seed if name == study.HYBRID else
                                   100 <= i < 140 if name == study.QR else i < 20)
                            t = 1 if win and i%2 == 0 else 100
                            raw.write(f"{m},{seed},{name},{i},{int(win)},{t},0,30,1,0,0\n")
                            if name == study.HYBRID:
                                values = ["0"] * 101
                                values[t if win else 0] = "1"
                            else:
                                z = study.RETURNS[t] if win and name == study.QR else 0.
                                values = [str(z)] * 16 + [""] * 85
                            block.append(f"{m},{seed},{name},{i}," + ",".join(values) + "\n")
                        predicted.writelines(reversed(block))
        self.sign()
        tables = study.report(self.out)
        for k, expected in dict(summary=4, by_seed=30, by_family=12, by_map=48, by_map_seed=360,
                                paired=3, paired_by_seed=30, forecasts_summary=3,
                                forecasts_by_seed=30).items():
            self.assertEqual(len(tables[k]), expected)
        summary = {row["policy"]: row for row in tables["summary"]}
        self.assertEqual(summary["G4"]["episodes"], 2400)
        self.assertEqual(summary[study.HYBRID]["captures"], 5400)
        self.assertAlmostEqual(summary[study.HYBRID]["seed_sd_pp"], 5*stdev(range(10)))
        pairs = {(r["policy"], r["reference"]): r for r in tables["paired"]}
        diff = pairs[study.HYBRID, study.QR]
        self.assertEqual((diff["gained"], diff["lost"]), (5400, 4800))
        self.assertEqual(diff["delta_pp"], 2.5)
        self.assertAlmostEqual(diff["seed_ci95_low_pp"], 2.5-2.2621571628540993*5*stdev(range(10))/10**.5)
        self.assertAlmostEqual(diff["seed_ci95_high_pp"], 5-diff["seed_ci95_low_pp"])
        self.assertEqual(pairs[study.QR, study.FLOW]["delta_pp"], 10.)
        for row in tables["forecasts_summary"]:
            self.assertEqual(row["episodes"], 24000)
            self.assertAlmostEqual(row["crps"], .05*(1+.99**99) if row["policy"] == study.FLOW else 0.)
        with patch.object(study, "analyze", return_value=tables):
            study.report(self.out, check=True)
            (self.out / "forecasts_by_seed.csv").write_text("stale")
            with self.assertRaisesRegex(ValueError, "Stale report"):
                study.report(self.out, check=True)

    def test_changed_hash_and_incomplete_episodes(self):
        self.sign()
        with self.assertRaisesRegex(ValueError, "Incomplete episodes"):
            study.report(self.out)
        self.forecasts.write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            study.report(self.out)
        self.sign()
        (self.split / "oracle/maze_0.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            study.report(self.out)
        self.assertFalse((self.out / "REPORT.md").exists())

    def test_missing_duplicate_or_malformed_forecasts(self):
        cases = {(study.QR, "maze_0", 0): {0: study.p2.Episode(0, 100, 0, 0, 0)}}
        prefix = ["maze_0", 0, study.QR, 0]
        row = prefix + [0]*16 + [""]*85
        for rows, problem in (([], "Missing forecasts"), ([row, row], "duplicate forecast"),
                              ([row[:-1] + [0]], "padding"), ([row[:-1]], "Malformed forecast")):
            with self.subTest(problem=problem):
                self.forecasts.write_text(self.header)
                with self.forecasts.open("a", newline="") as f:
                    csv.writer(f).writerows(rows)
                with self.assertRaisesRegex(ValueError, problem):
                    study.forecast_tables(self.forecasts, cases, {})


if __name__ == "__main__":
    unittest.main()
