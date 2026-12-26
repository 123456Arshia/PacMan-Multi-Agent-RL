#!/usr/bin/env python3
"""Build or check the 36-map split of the matched-controls study.

Uses the unchanged phase 2 generator, solver filters and start sampler. Each of
the six family and boundary strata draws from three disjoint blocks of generator
seeds and keeps the first two eligible layouts per block, giving six per stratum.
More maps than the horizon split, because maps dominate its uncertainty.
"""
import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = 3


def controls_protocol():
    # A private module instance, so the phase 2 settings stay as they are.
    spec = importlib.util.spec_from_file_location("_controls_protocol", Path(__file__).with_name("phase2_maps.py"))
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    protocol.BASE = Path("maps/controls")
    protocol.STRATA = protocol.STRATA * BLOCKS
    original_shapes = protocol.prior_shapes

    def prior_shapes():
        shapes, count = original_shapes()
        protocol.require(count >= 204, "All 204 earlier maps are required for novelty checks")
        return shapes, count

    def candidates(i):
        family, border = protocol.STRATA[i]
        first = 7001 + 100*i
        for seed in range(first, first+99):
            yield family, border, seed, f"controls_{family}_{'b' if border == 'yes' else 'nb'}_s{seed}"

    def list_text(names):
        header = "# Controls test split. Each row gives map, starts and opponent.\n"
        return header + "".join(f"{protocol.paths(m)[0]} {protocol.paths(m)[1]} P5\n" for m in names)

    protocol.candidates = candidates
    protocol.prior_shapes = prior_shapes
    protocol.list_text = list_text
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="verify frozen inputs without binaries")
    mode.add_argument("--build", action="store_true", help="regenerate and compare all artifacts")
    parser.add_argument("--bin", type=Path, default=ROOT / "build/imit/src/app")
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    protocol = controls_protocol()
    if args.build:
        protocol.build(args.bin.resolve(), args.jobs)
    protocol.check(ROOT)
