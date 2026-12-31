"""Pack a complete rerun in runs/controls/archive without changing the published study.

Run python3 -m controls_study.archive after all three evaluation suites. Then run
python3 scripts/controls_report.py --dir runs/controls/archive from the code/ directory.
"""
import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts import controls_report as report
from scripts.controls_report import ARMS, LONG, SEEDS, SHORT, digest, require

OUT = report.ROOT / "runs/controls"


def episodes(out, dest):
    """Validate all evaluation shards before packing them in [model, start] order."""
    pending = report.expected_blocks()
    index, names, lengths, captured, forecasts, scripted = [], [], [], [], [], []
    for path in sorted((out/"eval").glob("*.npz")):
        if path.name.endswith(".tmp.npz"):
            raise ValueError(f"Unfinished evaluation {path}")
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
            require(isinstance(meta, dict) and set(meta) == {"map", "split", "evader"}
                    and all(isinstance(v, str) for v in meta.values()), f"Invalid metadata in {path}")
            suite = path.name.split("-")[0]
            key = suite, meta["split"], meta["evader"], meta["map"]
            require(path.name == f"{suite}-{meta['map']}-{meta['evader'].replace(':', '')}.npz",
                    f"Mismatched evaluation filename {path}")
            models, steps, won, forecast, g4 = (f[k] for k in ("models", "steps", "captured", "forecast", "g4"))
            report.check_block(pending, key, models, steps, won, forecast, g4)
            index.append(dict(suite=suite, **meta, models=len(models), starts=len(g4)))
            names.append(models)
            lengths.append(steps.ravel())
            captured.append(won.ravel())
            forecasts.append(forecast.ravel().astype(np.float16))
            scripted.append(g4)
    report.check_complete(pending)
    np.savez_compressed(dest/"episodes.npz", index=json.dumps(index), models=np.concatenate(names),
                        steps=np.concatenate(lengths), captured=np.concatenate(captured),
                        forecast=np.concatenate(forecasts), g4=np.concatenate(scripted))
    print(len(index), "blocks", sum(map(len, lengths)), "episodes")


def check_frozen(out):
    """Recheck all run inputs covered by the trainer's manifest before merging."""
    frozen = json.loads((out/"frozen.json").read_text())
    files = {"run.json"}
    for seed in SEEDS:
        for arm in ARMS:
            stem = f"{arm}_s{seed}"
            files.update((f"models/{stem}.pt", f"train/{stem}.csv", f"curves/{stem}.csv"))
    require(set(frozen) == files, "Incomplete frozen training manifest")
    for name in files:
        require(digest(out/name) == frozen[name], f"Frozen file changed: {name}")


def merge(out, dest, kind):
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            path = out/kind/f"{arm}_s{seed}.csv"
            with path.open() as f:
                part = list(csv.DictReader(f))
            require(part and all((int(r["seed"]), r["arm"]) == (seed, arm) for r in part),
                    f"Wrong run in {path}")
            if kind == "train":
                require(len(part) == LONG and all(int(r["batch"]) == i and int(r["transitions"]) == 2560
                        and int(r["updates"]) == 40 for i, r in enumerate(part)), f"Incomplete log {path}")
            rows.extend(part)
    with (dest/f"{kind}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def weights(out, dest):
    import torch

    (dest/"models").mkdir()
    for seed in SEEDS:
        states = {}
        for arm in ARMS:
            path = out/"models"/f"{arm}_s{seed}.pt"
            checkpoint = torch.load(path, weights_only=True, map_location="cpu")
            require((checkpoint["seed"], checkpoint["arm"]) == (seed, arm)
                    and set(checkpoint["states"]) == {SHORT, LONG}, f"Wrong checkpoint {path}")
            states[arm] = checkpoint["states"]
        torch.save(dict(seed=seed, states=states), dest/"models"/f"seed{seed}.pt")


def archive(out=OUT):
    target = out/"archive"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Archive already exists. Move {target} before packing a new run.")
    require((out/"eval").is_dir(), f"Missing evaluations in {out}. Run all three evaluation suites first.")
    with TemporaryDirectory(dir=out) as tmp:
        dest = Path(tmp)/"archive"
        dest.mkdir()
        episodes(out, dest)
        check_frozen(out)
        merge(out, dest, "train")
        merge(out, dest, "curves")
        report.validation_grid(dest)
        weights(out, dest)
        for name in ("run.json", "frozen.json"):
            shutil.copyfile(out/name, dest/name)
        shutil.copyfile(report.DATA/"PROTOCOL.md", dest/"PROTOCOL.md")
        (dest/"SHA256SUMS").write_text("".join(f"{digest(dest/name)}  {name}\n" for name in report.ARCHIVE_FILES))
        report.verify(dest)
        dest.rename(target)
    print("Wrote", target)


if __name__ == "__main__":
    try:
        archive()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Cannot pack the controls archive: {exc}") from exc
