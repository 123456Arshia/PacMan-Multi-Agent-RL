"""Check the research evidence from a checkout, offline and without retraining."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# Each entry names a read-only command. Never run a generator in its write mode.
OFFLINE = (
    "horizon_maps.py --check", "controls_maps.py --check", "controls_guarantees.py --check",
    "check_study.py", "opening_outcomes.py --check", "horizon_diagnostics.py --check",
    "build_demo.py --check", "pursuit_figure.py --check", "paper_tables.py --check",
)
ANALYSIS = (
    "controls_report.py --check", "controls_review.py --check", "known_vs_new.py --check",
    "capture_timing.py --check", "paper_stats.py --check", "paper_selection.py --check",
)
MODELS = ("paper_clock.py --check", "paper_forecasts.py --check")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_sources(root):
    """Check the frozen input lists without replacing historical hashes with current ones."""
    revisions = json.loads((root / "results/source_revisions.json").read_text())
    changed = set()
    count = 0
    for study in ("phase2", "horizon", "controls"):
        folder = root / "results" / study
        manifest = {name: value for value, name in (
            line.split(maxsplit=1) for line in (folder / "SHA256SUMS").read_text().splitlines())}
        for name in ("run.json", "frozen.json"):
            if digest(folder / name) != manifest[name]:
                raise ValueError(f"{study} archive mismatch in {name}")
        inputs = json.loads((folder / "run.json").read_text())["source"]
        for name, original in inputs.items():
            current = digest(root / name)
            if current != original:
                if revisions.get(name) != {"original": original, "revised": current}:
                    raise ValueError(f"Unexpected change to {study} input {name}")
                changed.add(name)
            count += 1
    if changed != revisions.keys():
        raise ValueError("The recorded source revisions do not match this checkout")
    print(f"Checked {count} source entries. Reviewed changes to experimental inputs: {', '.join(sorted(changed))}",
          flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--stdlib", action="store_true", help="run the Python standard library subset only")
    mode.add_argument("--models", action="store_true", help="also check frozen models with PyTorch and _engine")
    cli.add_argument("--forecasts", action="store_true", help="also check the restored horizon forecast stream")
    args = cli.parse_args()
    if sys.version_info < (3, 11):
        cli.error("Use Python 3.11 or later.")
    if not (ROOT / "results/source_revisions.json").is_file():
        cli.error("Run python3.11 prepare.py from code/ first.")
    if args.forecasts and not (ROOT / "results/horizon/forecasts.f32").is_file():
        cli.error("Restore the stream first with python scripts/fetch_forecasts.py --study horizon")
    env = os.environ.copy()
    # The bootstrap multiplies many small matrices. Avoid BLAS thread oversubscription.
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONPATH"] = os.pathsep.join(str(ROOT / name) for name in ("build/python", "python"))
    commands = list(OFFLINE)
    if not args.stdlib:
        commands.extend(ANALYSIS)
    if args.models:
        commands.extend(MODELS)
    if args.forecasts:
        commands.append("horizon_report.py --check")
    try:
        verify_sources(ROOT)
    except (ValueError, OSError, KeyError) as error:
        cli.exit(1, f"Source verification failed: {error}\n")
    for command in commands:
        script, *flags = command.split()
        opts = ["-E", "-S"] if command in OFFLINE or script == "horizon_report.py" else []
        print(f"\nChecking {script}", flush=True)
        result = subprocess.run([sys.executable, "-B", *opts, f"scripts/{script}", *flags],
                                cwd=ROOT, env=env)
        if result.returncode:
            cli.exit(1, f"Failed: {command}. See ../GUIDE.md for setup and inputs.\n")
    print(f"\nAll {len(commands)} requested checks passed.")


if __name__ == "__main__":
    main()
