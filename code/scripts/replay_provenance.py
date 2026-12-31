"""Validate the training replay and its links to the published study without SciPy or NumPy."""
import csv
import hashlib
import math
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(folder, names):
    listed = dict(reversed(line.split(maxsplit=1)) for line in (folder / "SHA256SUMS").read_text().splitlines())
    for name in names:
        if listed.get(name) != digest(folder / name):
            raise ValueError(f"Changed or unlisted input: {folder / name}")


def verify_training(root, arms, meta, maps, names):
    """Apply the train24 checks in controls_review.load_replay to both report builders."""
    data = root / "results/controls"
    review = data / "review"
    teachers = root / "results/phase2"
    for key, path in (("source_manifest", data / "SHA256SUMS"),
                      ("teacher_manifest", teachers / "SHA256SUMS"),
                      ("script_sha", root / "scripts/controls_review_replay.py")):
        if meta.get(key) != digest(path):
            raise ValueError(f"Training replay provenance mismatch: {key} differs from {path}")
    verify_files(review, ("training_replay.npz", "replay_inputs.csv"))
    verify_files(teachers, (f"models/gnn_il_s{s}.pt" for s in range(10)))
    expected = {f"{arm}/{s}" for arm in ("teacher", *arms) for s in range(10)}
    if (meta.get("split") != "train24" or meta.get("repeat_penalty") != 0
            or meta.get("starts_per_map") != 100 or sorted(meta.get("arms", [])) != sorted(arms)
            or len(names) != len(expected) or set(names) != expected):
        raise ValueError("Expected the greedy teacher and all long-budget arms on 100 training starts")

    inputs = [line.split() for line in (root / "maps/e3/imit_train_set.txt").read_text().splitlines()
              if line.strip() and not line.startswith("#")]
    with (review / "replay_inputs.csv").open() as stream:
        recorded = [r for r in csv.DictReader(stream) if r["split"] == "train24"]
    if (len(set(maps)) != 24 or maps != [Path(row[0]).stem for row in inputs]
            or maps != [r["map"] for r in recorded]):
        raise ValueError("Training replay map list differs from the archived inputs")
    for (maze, starts, evader), row in zip(inputs, recorded):
        if evader != "P5" or row["map_sha"] != digest(root / maze) or row["starts_sha"] != digest(root / starts):
            raise ValueError(f"Changed replay inputs: {maze}")


def verify_summary(rows, arms, known, new):
    """Check every row against the two sets of rates, including differences before rounding."""
    if sorted(r["policy"] for r in rows) != sorted(arms):
        raise ValueError("Expected one training summary per long-budget arm")
    for r in rows:
        policy = r["policy"]
        if (r["maps"], r["seeds"], r["starts_per_map"]) != ("24", "10", "100"):
            raise ValueError(f"Wrong training summary dimensions for {policy}")
        for prefix, rates in (("train", known), ("new36", new)):
            for suffix, value in (("teacher_pct", rates["teacher"]), ("policy_pct", rates[policy]),
                                  ("delta_pp", rates[policy] - rates["teacher"])):
                field = f"{prefix}_{suffix}"
                if not math.isclose(float(r[field]), value, abs_tol=1e-6):
                    raise ValueError(f"Stale review/training.csv for {policy}, field {field}")
