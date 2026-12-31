"""Synthetic paired episodes for the standard-library phase 2 report."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pursuit import phase2_report as report


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class Study(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.maps = ("a", "b")
        self.teams = ("il", "gnn_il")
        self.g4 = [dict(map="a", captures=0, episodes=2, steps=200),
                   dict(map="b", captures=1, episodes=2, steps=120)]
        self.rows = []
        for team in self.teams:
            for seed in (0, 1):
                for maze in self.maps:
                    # Deliberately reverse start order in the second arm.
                    for i in ((0, 1) if team == "il" else (1, 0)):
                        win = i == 0 if team == "il" else (i == 1 or (not seed and maze == "a"))
                        perfect = win and i == 0
                        steps = 10 if win else 100
                        self.rows.append(dict(seed=seed, policy=team, map=maze, start_id=i,
                                              captured=int(win), steps=steps, initial_T=20,
                                              optimal=steps if perfect else 8, revisits=0,
                                              switches=0, first_error="" if perfect else "3"))

    def analyze(self, times=None):
        write(self.folder / "test_g4.csv", self.g4)
        write(self.folder / "test_episodes.csv", self.rows)
        return report.analyze(self.folder, self.maps, (0, 1), self.teams, 2, times)

    def test_pairing_and_seed_dispersion(self):
        tables = self.analyze()
        self.assertEqual(len(tables["by_map_seed"]), 8)
        self.assertEqual(len(tables["by_map"]), 4)
        il, gnn = tables["summary"]
        self.assertEqual(il["capture_pct"], 50.)
        self.assertEqual(il["seed_sd_pp"], 0.)
        self.assertEqual(gnn["gap_pp"], 62.5 - 25.)
        self.assertAlmostEqual(gnn["seed_sd_pp"], 25 / 2**.5)
        self.assertAlmostEqual(gnn["in_play_pct"], 100*(10 + 7*8)/(5*10 + 3*100))
        self.assertEqual(gnn["captures_after_deviation"], 4)
        pair, = tables["paired"]
        self.assertEqual((pair["gained"], pair["lost"], pair["gained_after_deviation"]), (4, 3, 4))
        self.assertEqual((pair["seeds_ahead"], pair["seeds_tied"], pair["seeds_behind"]), (1, 1, 0))
        self.assertEqual(pair["delta_pp"], 12.5)
        self.assertAlmostEqual(pair["delta_sd_pp"], 25 / 2**.5)
        expected = {name: report.csv_text(rows) for name, rows in tables.items()}
        self.rows.reverse()
        self.assertEqual(expected, {name: report.csv_text(rows) for name, rows in self.analyze().items()})

    def test_all_factor_comparisons(self):
        self.teams = report.POLICIES
        self.rows = [dict(r, policy=team) for team in self.teams for r in self.rows
                     if r["policy"] == ("gnn_il" if team.startswith("gnn_") else "il")]
        t = self.analyze()
        pairs = {(r["policy"], r["reference"]): r["delta_pp"] for r in t["paired"]}
        self.assertEqual(len(pairs), 17)
        self.assertEqual(pairs["gnn_warm_qr", "warm_qr"], 12.5)
        self.assertEqual(pairs["gnn_warm_qr", "gnn_warm_dqn"], 0.)
        self.assertEqual(pairs["gnn_warm_dqn", "gnn_dqn"], 0.)
        self.assertEqual(pairs["warm_dqn", "il"], 0.)
        # Real run requirements stay strict even when every method is represented.
        with self.assertRaisesRegex(ValueError, "Incomplete episodes"):
            report.analyze(self.folder, self.maps, starts=2)

    def test_missing_and_duplicate_rows(self):
        self.rows.append(self.rows[0])
        with self.assertRaisesRegex(ValueError, "duplicate episode"):
            self.analyze()
        self.rows = self.rows[1:-1]
        with self.assertRaisesRegex(ValueError, "Incomplete episodes"):
            self.analyze()
        self.g4.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete G4"):
            self.analyze()

    def test_invalid_diagnostics_and_oracle_alignment(self):
        original = self.rows[0]
        for changes in (dict(seed=10), dict(start_id=2), dict(initial_T=19), dict(switches=1),
                        dict(first_error="2"), dict(optimal=2, first_error="4"),
                        dict(captured=0), dict(optimal=11), dict(steps=0)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.rows[0] = dict(original, **changes)
                self.analyze()
        self.rows[0] = original
        with self.assertRaisesRegex(ValueError, "Inconsistent episode"):
            self.analyze(times={("a", 0): 21})

    def test_reference_coverage(self):
        (self.folder / "oracle").mkdir()
        names = [f"m{i}" for i in range(12)]
        (self.folder / "test_set.txt").write_text("".join(
            f"test/{name}.txt starts/{name}.txt P5\n" for name in names))
        for name in names:
            rows = [dict(map=name, labels="p5", opponent="P5", start_id=i, T_start=20)
                    for i in range(200)]
            write(self.folder / "oracle" / f"{name}.csv", rows)
        expected, times = report.references(self.folder)
        self.assertEqual(expected, names)
        self.assertEqual(len(times), 2400)
        write(self.folder / "oracle/m11.csv", rows[:-1])
        with self.assertRaisesRegex(ValueError, "Incomplete phase 2"):
            report.references(self.folder)


if __name__ == "__main__":
    unittest.main()
