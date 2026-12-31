#!/usr/bin/env python3
"""Build or check the horizon test split using the unchanged phase 2 protocol."""
import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def horizon_protocol():
    # The original driver resolves BASE and candidates at call time. A private
    # module instance keeps the phase 2 split unchanged even in the same process.
    spec = importlib.util.spec_from_file_location("_horizon_protocol", Path(__file__).with_name("phase2_maps.py"))
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    protocol.BASE = Path("maps/horizon")
    original_shapes = protocol.prior_shapes

    def prior_shapes():
        shapes, count = original_shapes()
        protocol.require(count >= 192, "All 168 original, 12 phase 2 and 12 hybrid maps are required")
        return shapes, count

    def candidates(i):
        family, border = protocol.STRATA[i]
        first = 6001 + 100*i
        for seed in range(first, first+99):
            # Seed 6402 had two repeated positions. Preserve the grid and reroll
            # just its start set with a distinct deterministic stream name.
            suffix = "_draw2" if seed == 6402 else ""
            yield family, border, seed, f"horizon_{family}_{'b' if border == 'yes' else 'nb'}_s{seed}{suffix}"

    def list_text(names):
        header = "# Horizon frozen test split. Each row gives map, starts and opponent.\n"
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
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    protocol = horizon_protocol()
    if args.build:
        protocol.build(args.bin.resolve(), args.jobs)
    protocol.check(ROOT)
