"""Selection and precision diagnostics for the 14 long-budget P5 comparisons.

Run from the root with python3 scripts/paper_selection.py (NumPy and SciPy).
Uses the same paired map and seed draws as the nominal contrasts. These post hoc
sensitivities cover one family only. They do not correct for choosing the design,
the test split, the metric, or the budget after seeing other results.
"""
import argparse
from math import sqrt

import numpy as np
from scipy.stats import nct, t

import controls_report as report
from controls_review import LONG, NEW, TEACHER, components


def detectable_gain(variance, maps, seeds):
    """Approximate two-sided 5% test with plug-in crossed components, 80% power."""
    vm, vs, ve = variance
    parts = np.array([vm / maps, vs / seeds, ve / (maps * seeds)])
    dfs = np.array([maps - 1, seeds - 1, (maps - 1) * (seeds - 1)])
    se = sqrt(parts.sum())
    df = parts.sum()**2 / np.sum(parts**2 / dfs)
    cutoff = t.ppf(.975, df)
    lo, hi = 0., 10.
    for _ in range(50):
        nc = (lo + hi) / 2
        power = nct.sf(cutoff, df, nc) + nct.cdf(-cutoff, df, nc)
        if power < .8:
            lo = nc
        else:
            hi = nc
    return se, hi * se


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="verify the published selection diagnostics")
    args = cli.parse_args()
    report.verify()
    study = report.Study()
    rates = study.rate
    teacher = rates[NEW + (TEACHER,)]
    differences = np.stack([rates[NEW + (f"controls/{arm}/{LONG}",)] - teacher
                            for arm in report.ARMS])
    report.require(differences.shape == (14, 36, 10), "Unexpected comparison family")
    gains = differences.mean(axis=(1, 2))
    best = int(gains.argmax())
    # Keep the same resampled maps AND seeds across all arms to preserve pairing.
    wm, ws = report.draws(*teacher.shape)
    centered = np.column_stack([((wm @ d) * ws).sum(1) for d in differences]) - gains
    maxima = centered.max(axis=1)
    half = np.percentile(np.abs(centered).max(axis=1), 95)
    gain = gains[best]
    print(f"Highest observed gain: {report.ARMS[best]} {gain:+.3f} pp")
    print(f"Centered draws: {len(maxima)}, mean maximum: {maxima.mean():.3f} pp, "
          f"fraction at least the observed gain: {np.mean(maxima >= gain):.4f}")
    print(f"Approximate simultaneous 95% band for this arm: [{gain-half:.3f}, {gain+half:.3f}] pp")
    if args.check:
        report.require(report.ARMS[best] == "hybrid_n5" and len(maxima) == 20000 and
                       np.allclose([gain, maxima.mean(), gain-half, gain+half],
                                   [2.986, 2.457, -3.545, 9.517], atol=.00051, rtol=0)
                       and abs(np.mean(maxima >= gain) - .3481) <= .000051,
                       "Selection estimates differ from the paper")
    variance = components(differences[best])
    for maps, seeds in ((36, 10), (100, 20)):
        se, threshold = detectable_gain(variance, maps, seeds)
        print(f"{maps} maps, {seeds} seeds: SE {se:.3f} pp, 80% detectable gain {threshold:.3f} pp")


if __name__ == "__main__":
    main()
