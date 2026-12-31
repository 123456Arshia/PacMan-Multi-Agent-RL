"""Verify the public demo against the restored evidence, including failure cases."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import study_counts as study


@unittest.skipUnless((study.DATA / "episodes.npz").is_file(), "run prepare.py first")
class StudyCountsTests(unittest.TestCase):
    def setUp(self):
        self.traces = json.loads((ROOT / "demo/study_replays.json").read_text())
        self.maze = "controls_maze_b_s7001"

    def test_matched_starts_and_totals(self):
        counts = study.load_counts(self.traces)
        self.assertEqual(len(counts), 36)
        for data in counts.values():
            self.assertEqual(set(data), {"P5", "P5eta:0.1", "P3"})
            for policies in data.values():
                self.assertEqual(len(policies), 16)
                for wins in policies.values():
                    self.assertEqual(len(wins), 10)
                    self.assertTrue(all(0 <= n <= 100 for n in wins))
        self.assertEqual(counts[self.maze]["P5"]["hybrid_n5"], [81, 91, 85, 95, 88, 71, 92, 61, 88, 87])
        for evader, teacher, hybrid in (("P5", 20952, 22027), ("P5eta:0.1", 35667, 30023),
                                        ("P3", 35727, 33807)):
            for policy, expected in (("teacher", teacher), ("hybrid_n5", hybrid)):
                self.assertEqual(sum(sum(c[evader][policy]) for c in counts.values()), expected)

    def test_family_error_is_visible_even_when_global_rate_is_correct(self):
        counts = study.load_counts()
        policies = counts[self.maze]["P5"]
        policies["teacher"][0] += 1
        counts["controls_rooms_b_s7201"]["P5"]["teacher"][0] -= 1
        with self.assertRaisesRegex(ValueError, "by_family.csv"):
            study._check_tables(counts, policies)

    def test_absent_map(self):
        self.traces.pop(self.maze)
        with self.assertRaisesRegex(ValueError, "one replay"):
            study.load_counts(self.traces)

    def test_wrong_outcome(self):
        game = self.traces[self.maze]["policies"]["hybrid_n5"]
        game["captured"] = not game["captured"]
        with self.assertRaisesRegex(ValueError, "differs from archive"):
            study.load_counts(self.traces)

    def test_wrong_duration(self):
        game = self.traces[self.maze]["policies"]["teacher"]
        game["steps"] -= 1
        game["frames"].pop()
        with self.assertRaisesRegex(ValueError, "differs from archive"):
            study.load_counts(self.traces)

    def test_illegal_step_with_unchanged_outcome(self):
        frames = self.traces[self.maze]["policies"]["teacher"]["frames"]
        frames[1][1] = frames[0][1]  # a pursuer cannot stand still
        with self.assertRaisesRegex(ValueError, "Illegal move"):
            study.load_counts(self.traces)

    def test_both_demos_work_as_local_files_and_on_pages(self):
        import build_demo

        for template, data in (("study.html", build_demo.study_payload()),
                               ("template.html", build_demo.payload())):
            for hosted in (True, False):
                with self.subTest(template=template, hosted=hosted):
                    html = build_demo.render(template, data, hosted)
                    self.assertNotIn("/*DATA*/null", html)
                    self.assertNotIn("<script src=", html)
                    self.assertNotIn('href="shared.css"', html)
                    for page in ("index.html", "benchmark.html"):
                        self.assertIn(f'href="{page}"', html)
                    root = "" if hosted else "../../../"
                    self.assertIn(f'href="{root}paper.pdf"', html)
                    docs = build_demo.GITHUB + "/" if hosted else root
                    self.assertIn(f'href="{docs}GUIDE.md"', html)
