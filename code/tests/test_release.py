"""Check archive safety and the public matched-game table."""
import csv
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prepare


class RestoreTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "evidence.zip"
        self.csv = self.root / "summary.csv"
        self.csv.write_bytes(b"original")
        with ZipFile(self.archive, "w") as bundle:
            bundle.writestr("maps/one.txt", "map")
            bundle.writestr("results/summary.csv", self.csv.read_bytes())
        self.enterContext(patch.object(prepare, "TABLES", {"summary.csv": "results/summary.csv"}))
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        self.enterContext(patch.object(prepare, "SHA256", digest))

    def test_read_only_check_and_idempotent_restore(self):
        with self.assertRaisesRegex(ValueError, "Missing"):
            prepare.restore(self.archive, self.root, check_only=True)
        self.assertFalse((self.root / "maps").exists())
        self.assertEqual(prepare.restore(self.archive, self.root), (2, 2))
        self.assertEqual(prepare.restore(self.archive, self.root), (2, 0))
        self.assertEqual(prepare.restore(self.archive, self.root, check_only=True), (2, 0))

    def test_edits_block_all_writes(self):
        local = self.root / "results/summary.csv"
        local.parent.mkdir()
        local.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "Local changes"):
            prepare.restore(self.archive, self.root)
        self.assertEqual(local.read_bytes(), b"edited")
        self.assertFalse((self.root / "maps").exists())

    def test_changed_summary_or_archive(self):
        self.csv.write_bytes(b"edited")
        with self.assertRaisesRegex(ValueError, "differs"):
            prepare.restore(self.archive, self.root)
        self.archive.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare.restore(self.archive, self.root)
        self.assertFalse((self.root / "maps").exists())

    def test_symlink_destination_is_rejected(self):
        (self.root / "maps").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            prepare.restore(self.archive, self.root)
        self.assertFalse((self.root / "one.txt").exists())


class TimingTests(unittest.TestCase):
    def test_cumulative_wins_and_discordant_pairs(self):
        with (ROOT.parent / "results/capture_timing.csv").open() as data:
            rows = list(csv.DictReader(data))
        self.assertEqual([int(r["turn"]) for r in rows], [25, 50, 75, 100])
        for field in ("teacher_wins", "hybrid_wins"):
            wins = [int(r[field]) for r in rows]
            self.assertEqual(wins, sorted(wins))
        for row in rows:
            pairs = int(row["pairs"])
            self.assertEqual(pairs, 36 * 10 * 100)
            gain = int(row["hybrid_wins"]) - int(row["teacher_wins"])
            self.assertEqual(gain, int(row["hybrid_only"]) - int(row["teacher_only"]))
            self.assertAlmostEqual(100 * gain / pairs, float(row["delta_pp"]), places=3)
        self.assertEqual(int(rows[-1]["hybrid_wins"]) - int(rows[-1]["teacher_wins"]), 1075)
