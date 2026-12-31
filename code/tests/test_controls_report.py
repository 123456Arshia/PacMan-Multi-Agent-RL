"""Check the matched-controls statistics on synthetic data with known answers."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import numpy as np
    import controls_report as c
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires NumPy")
class StatisticsTests(unittest.TestCase):
    def test_constant_gap_has_a_zero_width_interval(self):
        a = np.random.default_rng(0).random((36, 10))*50
        r = c.contrast(a + 4, a)
        for key in ("delta_pp", "low_pp", "high_pp", "seeds_low_pp", "seeds_high_pp"):
            self.assertAlmostEqual(r[key], 4)
        self.assertEqual((r["seeds_ahead"], r["maps_ahead"], r["resolved"]), (10, 36, 1))

    def test_map_variation_widens_only_the_two_way_interval(self):
        rng = np.random.default_rng(1)
        gap = np.repeat(rng.normal(3, 20, (12, 1)), 10, axis=1) + rng.normal(0, 1, (1, 10))
        r = c.contrast(gap, np.zeros_like(gap))
        self.assertLess(r["seeds_high_pp"] - r["seeds_low_pp"], 3)
        # The bootstrap standard error of the map mean is the population SD over sqrt(maps).
        expected = 2*1.96*gap.mean(1).std()/12**.5
        self.assertAlmostEqual((r["high_pp"] - r["low_pp"])/expected, 1, delta=.08)

    def test_interval_smoke_on_one_synthetic_variance_setting(self):
        rng = np.random.default_rng(2)
        hits = 0
        with mock.patch.object(c, "DRAWS", 1000):
            for _ in range(300):
                d = 2 + rng.normal(0, 8, (36, 1)) + rng.normal(0, 4, (1, 10)) + rng.normal(0, 5, (36, 10))
                low, high = c.interval(d, c.resample(36, 10, rng))
                hits += low <= 2 <= high
        # One illustrative Gaussian setting, not a guarantee for other samples.
        self.assertGreater(hits/300, .87)
        self.assertLess(hits/300, .99)

    def test_calibration_error(self):
        prob = np.repeat([.25, .75], 1000)
        hit = np.r_[np.arange(1000) < 250, np.arange(1000) < 750]
        self.assertAlmostEqual(c.ece(prob, hit), 0)
        self.assertAlmostEqual(c.ece(np.full(1000, .9), np.arange(1000) < 600), .3)
        self.assertAlmostEqual(c.ece(np.ones(10), np.ones(10, bool)), 0)

    def test_logistic_recovers_an_overconfident_forecast(self):
        rng = np.random.default_rng(3)
        z = rng.normal(0, 1.5, 40000)
        hit = rng.random(40000) < 1/(1 + np.exp(-(.5*z - 1)))
        slope, shift = c.logistic(z, hit.astype(float))
        self.assertAlmostEqual(slope, .5, delta=.04)
        self.assertAlmostEqual(shift, -1, delta=.04)
        # Constant outcomes must stay finite.
        self.assertTrue(np.isfinite(c.logistic(z[:50], np.ones(50))).all())

    def test_logistic_converges_from_saturated_forecasts(self):
        # Forecasts pinned near one made undamped Newton steps diverge.
        rng = np.random.default_rng(4)
        z = np.r_[np.full(900, 13.8), rng.normal(6, 3, 300)]
        hit = (rng.random(1200) < .43).astype(float)
        slope, shift = c.logistic(z, hit)
        fitted = 1/(1 + np.exp(-(slope*z + shift)))
        self.assertAlmostEqual(fitted.mean(), hit.mean(), delta=.01)

    def test_table_check_tolerates_only_the_last_digit(self):
        old = c.text([dict(arm="qr", budget=48, capture_pct=54.3384)])
        self.assertEqual(old, "arm,budget,capture_pct\nqr,48,54.338\n")
        self.assertTrue(c.same(old, old.replace("54.338", "54.339")))
        for a, b in (("54.338", "54.341"), ("48", "49"), ("qr", "flow"), ("54.338\n", "54.338\nqr,48,1.000\n")):
            self.assertFalse(c.same(old, old.replace(a, b)), (a, b))

    def test_logit_is_bounded(self):
        self.assertTrue(np.isfinite(c.logit(np.array([0., 1.]))).all())


if __name__ == "__main__":
    unittest.main()
