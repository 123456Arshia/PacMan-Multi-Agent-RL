"""Synthetic paired starts with different input orders and repeated start IDs."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from opening_outcomes import partition


class OpeningOutcomes(unittest.TestCase):
    def test_group_and_outcome_are_independent(self):
        # Include each opening × outcome combination once.
        primary, reference = {}, {}
        for p in (True, False):
            for r in (True, False):
                for win in (0, 1):
                    for other in (0, 1):
                        key = ("a" if p else "b", int(r), 2 * win + other)
                        primary[key] = p, win
                        reference[key] = r, other
        result = partition(primary, dict(reversed(list(reference.items()))))
        self.assertEqual(set(result), {"both", "primary_only", "reference_only", "neither"})
        for counts in result.values():
            self.assertEqual(counts, dict(both_capture=1, both_timeout=1, gained=1, lost=1))

    def test_direction_and_empty_strata(self):
        result = partition({"a": (True, 0)}, {"a": (False, 1)})
        self.assertEqual(result["primary_only"], {"lost": 1})
        self.assertEqual(result["reference_only"].total(), 0)

    def test_different_keys_are_not_pairs(self):
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            partition({"a": (True, 1)}, {"b": (True, 0)})
