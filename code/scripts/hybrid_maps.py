#!/usr/bin/env python3
"""Build or check the hybrid test split using the unchanged phase 2 protocol."""
import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def hybrid_protocol():
    # The original driver resolves BASE and candidates at call time. A private
    # module instance keeps the phase 2 split unchanged even in the same process.
    spec = importlib.util.spec_from_file_location("_hybrid_protocol", Path(__file__).with_name("phase2_maps.py"))
    protocol = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(protocol)
    protocol.BASE = Path("maps/hybrid")
    original_shapes = protocol.prior_shapes

    def prior_shapes():
        shapes, count = original_shapes()
        protocol.require(count >= 180, "All 168 original and 12 phase 2 maps are required")
        return shapes, count

    def candidates(i):
        family, border = protocol.STRATA[i]
        first = 5001 + 100*i
        for seed in range(first, first+99):
            yield family, border, seed, f"hybrid_{family}_{'b' if border == 'yes' else 'nb'}_s{seed}"

    def list_text(names):
        header = "# Hybrid frozen test split. Each row gives map, starts and opponent.\n"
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
    protocol = hybrid_protocol()
    if args.build:
        protocol.build(args.bin.resolve(), args.jobs)
    protocol.check(ROOT)
