"""Numerical fixtures for the retrospective statistical sensitivity analysis."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import numpy as np
    import controls_review as review
except ImportError:
    review = None


@unittest.skipIf(review is None, "requires NumPy and SciPy")
class ReviewStatisticsTests(unittest.TestCase):
    def test_holm_adjustment_preserves_original_order(self):
        np.testing.assert_allclose(review.holm([.03, .01, .04]), [.06, .03, .06])

    def test_stratified_draws_keep_exact_design_balance(self):
        maps = [f"controls_{family}_{border}_s{i}"
                for family in ("maze", "rooms", "open")
                for border in ("b", "nb") for i in range(2)]
        with mock.patch.object(review.c, "DRAWS", 100):
            wm, ws = review.stratified_weights(maps)
        np.testing.assert_allclose(wm.reshape(100, 6, 2).sum(2), 1/6)
        np.testing.assert_allclose(ws.sum(1), 1.)

    def test_crossed_additive_variance_components(self):
        maps = np.array([-2., 0., 2.])
        seeds = np.array([-1., 1., -1., 1.])
        d = 5 + maps[:, None] + seeds[None, :]
        np.testing.assert_allclose(review.components(d), [maps.var(ddof=1), seeds.var(ddof=1), 0.])
        lo, hi, p = review.crossed_t(d)
        self.assertAlmostEqual((lo + hi)/2, 5.)
        self.assertLess(p, .05)

    def test_auc_uses_average_ranks_for_ties(self):
        self.assertAlmostEqual(review.auc(np.array([.25, .5, .5, .75]),
                                         np.array([False, False, True, True])), .875)


if __name__ == "__main__":
    unittest.main()
