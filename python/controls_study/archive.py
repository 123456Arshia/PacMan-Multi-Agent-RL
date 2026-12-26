"""Copy the finished study from runs/controls into results/controls.

Writes one compressed file with every episode's length, outcome and forecast, one
weight file per seed, merged training logs and curves, and a SHA-256 manifest.
Run python3 -m controls_study.archive after all three evaluation suites.
"""
import csv
import json
import shutil

import numpy as np
import torch

from pursuit import phase2 as p
from .learner import ARMS
from .run import OUT

DEST = p.ROOT / "results/controls"


def episodes():
    """Concatenate shards along [model, start] with a small index of the blocks."""
    index, steps, captured, forecast, g4 = [], [], [], [], []
    names = []
    for path in sorted((OUT/"eval").glob("*.npz")):
        if path.name.endswith(".tmp.npz"):
            raise ValueError(f"Unfinished evaluation {path}")
        with np.load(path) as f:
            meta = json.loads(str(f["meta"]))
            index.append(dict(suite=path.name.split("-")[0], **meta, models=len(f["models"]),
                              starts=f["steps"].shape[1]))
            names.append(f["models"])
            steps.append(f["steps"].ravel())
            captured.append(f["captured"].ravel())
            forecast.append(f["forecast"].ravel())
            g4.append(f["g4"])
    np.savez_compressed(DEST/"episodes.npz", index=json.dumps(index), models=np.concatenate(names),
                        steps=np.concatenate(steps), captured=np.concatenate(captured),
                        forecast=np.concatenate(forecast).astype(np.float16), g4=np.concatenate(g4))
    print(len(index), "blocks", sum(map(len, steps)), "episodes")


def merge(kind):
    rows = []
    for seed in p.SEEDS:
        for arm in ARMS:
            with (OUT/kind/f"{arm}_s{seed}.csv").open() as f:
                rows += list(csv.DictReader(f))
    p.write_csv(DEST/f"{kind}.csv", rows)


def weights():
    (DEST/"models").mkdir(exist_ok=True)
    for seed in p.SEEDS:
        states = {arm: torch.load(OUT/"models"/f"{arm}_s{seed}.pt", weights_only=True)["states"]
                  for arm in ARMS}
        torch.save(dict(seed=seed, states=states), DEST/"models"/f"seed{seed}.pt")


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    episodes()
    merge("train")
    merge("curves")
    weights()
    for name in ("run.json", "frozen.json"):
        shutil.copyfile(OUT/name, DEST/name)
    files = [DEST/n for n in ("PROTOCOL.md", "run.json", "frozen.json", "episodes.npz",
                              "train.csv", "curves.csv")] + sorted((DEST/"models").glob("*.pt"))
    (DEST/"SHA256SUMS").write_text("".join(f"{p.digest(f)}  {f.relative_to(DEST)}\n" for f in files))
