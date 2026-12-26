"""Small synthetic fixtures with interleaved binary forecasts. No model files."""
import csv
import hashlib
from pathlib import Path
from statistics import stdev
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import horizon_report as study


class Scoring(unittest.TestCase):
    def test_brier_and_crps(self):
        probs = [.25, .5] + [0.]*98 + [.25]
        atoms = [(0., .25), (1., .5), (.99**99, .25)]
        for y in (0., .99**99, .99**7, 1.):
            result = study.score("horizon_il", probs, y)
            crps = sum(p*abs(x-y) for x, p in atoms)
            crps -= .5 * sum(w*p*abs(x-z) for x, p in atoms for z, w in atoms)
            self.assertAlmostEqual(result["crps"], crps)
            self.assertAlmostEqual(result["predicted_mean"], .5 + .25*.99**99)
            self.assertAlmostEqual(result["predicted_capture"], .75)
            self.assertAlmostEqual(result["brier"], (.75-int(y > 0))**2)
            self.assertEqual(result["positive_gap_fraction"], 0.)

    def test_unclipped_particles(self):
        z = [-1., 2., .1, .99**99, .4, .5, 1., 0.] * 2
        expected = sum(abs(v-1) for v in z)/16 - sum(abs(v-w) for v in z for w in z)/512
        for name in ("flow", "qr"):
            result = study.score(name, z, 1.)
            self.assertAlmostEqual(result["crps"], expected)
            self.assertEqual(result["positive_gap_fraction"], .125)
            self.assertEqual(result["outside_unit_fraction"], .25)
            self.assertNotIn("brier", result)

    def test_invalid_forecasts(self):
        for name, z in (("flow", [float("inf")]*16), ("clock", [float("nan")]*101),
                        ("qr", [0.]*17), ("full", [0.]*101), ("base", [-.5, 1., .5] + [0.]*98)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                study.score(name, z, 0.)


def sign(folder, root, files):
    (folder / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n" for p in files))


class Study(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for obj, field, value in ((study, "ROOT", root), (study.p2, "STARTS", 4)):
            changed = patch.object(obj, field, value)
            changed.start()
            self.addCleanup(changed.stop)
        self.out = root / "results/horizon"
        self.out.mkdir(parents=True)
        self.split = root / "maps/horizon"
        for sub in ("oracle", "test", "starts"):
            (self.split / sub).mkdir(parents=True)
        meta = ["map,family,border,decision"]
        index = []
        g4 = ["map,captures,episodes,steps"]
        names = [f"{f}_{i}" for f in ("maze", "rooms", "open") for i in range(4)]
        for i, m in enumerate(names):
            meta.append(f"{m},{m.split('_')[0]},{'yes' if i%2 else 'no'},keep")
            index.append(f"maps/horizon/test/{m}.txt maps/horizon/starts/{m}_test.txt P5")
            g4.append(f"{m},1,4,310")
            (self.split / "test" / f"{m}.txt").write_text("synthetic")
            (self.split / "starts" / f"{m}_test.txt").write_text("synthetic")
            (self.split / "oracle" / f"{m}.csv").write_text("map,labels,opponent,start_id,T_start\n"
                + "".join(f"{m},p5,P5,{j},30\n" for j in range(4)))
        (self.split / "STATS.csv").write_text("\n".join(meta))
        (self.split / "test_set.txt").write_text("\n".join(index))
        sign(self.split, root, [p for p in self.split.rglob("*") if p.is_file()])
        (self.out / "test_g4.csv").write_text("\n".join(g4))

        self.episodes = self.out / "test_episodes.csv"
        self.pred = self.out / "forecasts.f32"
        probs = struct.pack("<101f", .25, .5, *([0.]*98), .25)
        with self.episodes.open("w", newline="") as f, self.pred.open("wb") as g:
            rows = csv.writer(f)
            rows.writerow("map seed policy start_id captured steps optimal initial_T first_error revisits switches".split())
            for m in reversed(names):
                for s in range(10):
                    for i in (3, 0, 2, 1):
                        for name in reversed(study.POLICIES):
                            won = i < 2 + (s >= 5) if name == "horizon_il" else i == 1
                            rows.writerow((m, s, name, i, int(won), 1 if won else 100, 0, 30, 1, 0, 0))
                            if name in ("flow", "qr"):
                                g.write(struct.pack("<16f", *([float(won and name == "qr")] * 16)))
                            else:
                                g.write(probs)
        self.sign()

    def sign(self):
        sign(self.out, self.out, [self.out / filename for filename in study.RAW])

    def test_complete_synthetic_report_and_paired_intervals(self):
        tables = study.report(self.out)
        for table, n in dict(summary=13, by_seed=120, by_map=156, by_map_seed=1440, by_family=39,
                             paired=34, paired_by_seed=340, forecasts_summary=12,
                             forecasts_by_seed=120).items():
            self.assertEqual(len(tables[table]), n)
        self.assertEqual([r["policy"] for r in tables["summary"]],
                         "base clock nstep imitate priority calibrate mask clock_il horizon_il full qr flow G4".split())
        contrasts = {(r["policy"], r["reference"]): r for r in tables["paired"]}
        self.assertEqual(len(contrasts), 34)
        for pair in (("clock_il", "clock"), ("clock_il", "imitate"), ("horizon_il", "clock_il"),
                     ("full", "horizon_il"), ("qr", "flow")):
            self.assertIn(pair, contrasts)
        for name in study.HYBRIDS:
            for ref in ("qr", "flow"):
                self.assertIn((name, ref), contrasts)
        diff = contrasts["horizon_il", "base"]
        self.assertEqual((diff["gained"], diff["lost"]), (180, 0))
        self.assertAlmostEqual(diff["delta_pp"], 37.5)
        margin = 2.2621571628540993 * stdev([25., 50.]*5) / 10**.5
        self.assertAlmostEqual(diff["seed_ci95_low_pp"], 37.5-margin)
        self.assertAlmostEqual(diff["seed_ci95_high_pp"], 37.5+margin)
        forecasts = {r["policy"]: r for r in tables["forecasts_summary"]}
        self.assertEqual(forecasts["qr"]["crps"], 0.)
        self.assertAlmostEqual(forecasts["flow"]["crps"], .25)
        self.assertAlmostEqual(forecasts["horizon_il"]["predicted_capture"], .75)
        self.assertAlmostEqual(forecasts["horizon_il"]["observed_capture"], .625)
        self.assertAlmostEqual(forecasts["horizon_il"]["brier"], .625*.25**2 + .375*.75**2)
        with (self.out / "forecasts_summary.csv").open() as f:
            self.assertTrue(all(r["brier"] == "" for r in csv.DictReader(f) if r["policy"] in ("qr","flow")))
        with patch.object(study, "analyze", return_value=tables):
            study.report(self.out, check=True)
            (self.out / "paired.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "Stale report"):
                study.report(self.out, check=True)

    def test_corrupt_binary(self):
        raw = self.pred.read_bytes()
        self.pred.write_bytes(raw[:-1])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            study.analyze(self.out)
        for payload, message in ((raw[:-1], "Truncated"), (raw + b"x", "Trailing"),
                                 (struct.pack("<f", float("nan")) + raw[4:], "nonfinite")):
            self.pred.write_bytes(payload)
            self.sign()
            with self.assertRaisesRegex(ValueError, message):
                study.analyze(self.out)

    def test_missing_episode_and_changed_reference(self):
        self.episodes.write_text("\n".join(self.episodes.read_text().splitlines()[:-1]))
        self.sign()
        with self.assertRaisesRegex(ValueError, "Incomplete episodes"):
            study.report(self.out)
        (self.split / "oracle/maze_0.csv").write_text("changed")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            study.report(self.out)
        self.assertFalse((self.out / "REPORT.md").exists())


if __name__ == "__main__":
    unittest.main()
