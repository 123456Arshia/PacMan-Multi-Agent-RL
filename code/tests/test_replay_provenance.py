"""Prevent an earlier training replay or summary from being reused for a new study."""
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import paper_tables
import replay_provenance as provenance


def changed(path):
    """Simulate replacing one input without ever modifying the research archive."""
    digest = provenance.digest
    return mock.patch.object(provenance, "digest", lambda p: "0" * 64 if p == path else digest(p))


class ReplayProvenanceTests(unittest.TestCase):
    def test_paper_table_check_is_read_only_and_rejects_changed_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "build/paper/tables"
            original = "% Written by scripts/paper_tables.py\n" + "\n".join(paper_tables.capture()) + "\n"
            changed_result = original.replace("100.0", "99.9", 1)
            with mock.patch.object(paper_tables, "OUT", out), mock.patch("builtins.print"):
                paper_tables.output_table("capture", original, check=True)
                self.assertFalse(out.exists())
                paper_tables.output_table("capture", changed_result, check=False)
                self.assertEqual((out / "capture.tex").read_text(), changed_result)
                with self.assertRaisesRegex(ValueError, "capture table differs"):
                    paper_tables.output_table("capture", changed_result, check=True)

    def test_rejects_changed_training_sources(self):
        for path, key in (("results/controls/SHA256SUMS", "source_manifest"),
                          ("results/phase2/SHA256SUMS", "teacher_manifest"),
                          ("scripts/controls_review_replay.py", "script_sha"),
                          ("results/controls/review/replay_inputs.csv", "unlisted input"),
                          ("maps/e3/train/maze_b_s1002.txt", "Changed replay inputs")):
            with self.subTest(path=path), changed(ROOT / path), self.assertRaisesRegex(ValueError, key):
                paper_tables.checked_training()

    def test_rejects_stale_summaries_before_writing_any_table(self):
        read = paper_tables.rows
        for field in ("train_policy_pct", "new36_delta_pp", "train_seed_low_pp", "new36_stratified_high_pp",
                      "p_train_holm_14"):
            def stale(name):
                data = read(name)
                if name == "review/training":
                    data[-1][field] = "0"
                return data

            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "tables"
                with (mock.patch.object(paper_tables, "rows", stale),
                      mock.patch.object(paper_tables, "OUT", out),
                      mock.patch.object(sys, "argv", ["paper_tables.py"]),
                      self.assertRaisesRegex(ValueError, "Stale review/training.csv")):
                    paper_tables.main()
                self.assertFalse(out.exists())

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_known_rates_reject_replay_of_other_models(self):
        import known_vs_new
        with changed(ROOT / "results/controls/SHA256SUMS"), self.assertRaisesRegex(ValueError, "source_manifest"):
            known_vs_new.known_rates()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_comparison_csv_tolerates_only_small_numeric_differences(self):
        import known_vs_new as comparison
        rows = [dict(maps="all", controller="teacher", known_maps=24, new_maps=36,
                     new_pct=58.2, new_minus_known_low=-11.4003)]
        saved = comparison.csv_text(rows)
        with mock.patch.object(comparison, "CSV") as path:
            for value in ("58.2", "58.1990", "58.2010"):
                path.read_text.return_value = saved.replace("58.2000", value).replace("-11.4003", "-11.4004")
                comparison.check_csv(rows)
            for value in ("58.1989", "58.2011", "nan", "inf", "", "invalid"):
                path.read_text.return_value = saved.replace("58.2000", value)
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "Stale results/known_vs_new"):
                    comparison.check_csv(rows)
            path.write_text.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_comparison_csv_requires_exact_layout_and_identifiers(self):
        import known_vs_new as comparison
        rows = [dict(maps="all", controller=k, known_maps=24, new_maps=36, new_pct=58.2)
                for k in ("teacher", "hybrid")]
        header, first, last = comparison.csv_text(rows).splitlines(keepends=True)
        for data in (header + last + first, header + first, header + first + last * 2,
                     header.replace("maps,controller", "controller,maps") + first + last,
                     header + first.replace("24,", "24.0001,") + last,
                     header + first.replace("teacher", "other") + last,
                     header + first.replace(",58.2000", "") + last,
                     header + first.replace("58.2000", "58.2000,0") + last):
            with self.subTest(data=data), mock.patch.object(comparison, "CSV") as path:
                path.read_text.return_value = data
                with self.assertRaisesRegex(ValueError, "Stale results/known_vs_new"):
                    comparison.check_csv(rows)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "requires Matplotlib")
    def test_stale_comparison_blocks_all_figure_writes(self):
        import controls_figure as figures
        # Even a changed confidence limit with the same headline rates invalidates the figure.
        with (mock.patch.object(figures.report, "verify"), mock.patch.object(figures.report, "Study"),
              mock.patch.object(figures.known_vs_new, "comparison", return_value=[{"new_low": 12.3}]),
              mock.patch.object(figures.known_vs_new, "CSV") as csv_path,
              mock.patch.object(figures, "save") as save):
            csv_path.read_text.return_value = "new_low\n12.2000\n"
            with self.assertRaisesRegex(ValueError, "Stale results/known_vs_new.csv"):
                figures.main()
            save.assert_not_called()


if __name__ == "__main__":
    unittest.main()
