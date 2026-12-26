"""Check a complete Colab output without loading the model weights or running PyTorch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from pursuit.phase2_report import POLICIES, SEEDS, report


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(out):
    def need(ok, message):
        if not ok:
            raise ValueError(message)

    hashes = {}
    for line in (out/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (out/name).resolve()
        need(out.resolve() in path.parents and name not in hashes and sha(path)==digest, f"Bad hash for {name}")
        hashes[name] = digest
    need(all(name in hashes for name in ("frozen.json","run.json","test_episodes.csv","test_g4.csv",
                                          "examples.sha256","REPORT.md","summary.csv")), "Missing primary output")
    run = json.loads((out/"run.json").read_text())
    need(run["seeds"] == list(SEEDS) and run["policies"] == list(POLICIES) and
         not run["smoke"] and run["batches"]==48 and run["transitions_per_batch"]==2560
         and run["epochs"]==8, "Incorrect training protocol")
    for name, digest in run["source"].items():
        path = (ROOT/name).resolve()
        need(ROOT in path.parents and sha(path)==digest, f"Changed study input {name}")
    frozen = json.loads((out/"frozen.json").read_text())
    need(all(hashes.get(k)==v for k,v in frozen.items()), "Frozen training artifacts changed")
    train = {Path(s.split()[0]).stem for s in (ROOT/"maps/e3/imit_train_set.txt").read_text().splitlines()
             if s.strip() and not s.startswith("#")}
    for seed in SEEDS:
        order = None
        for policy in POLICIES:
            stem = f"{policy}_s{seed}"
            log = f"train/{stem}.csv"
            need(log in frozen and f"models/{stem}.pt" in frozen, f"Missing run {stem}")
            with (out/log).open() as f:
                rows = list(csv.DictReader(f))
            need(all(int(r["seed"])==seed and r["policy"]==policy for r in rows), stem)
            if policy.endswith("il"):
                need([int(r["epoch"]) for r in rows]==list(range(1,9)) and
                     all(int(r["states"])==85997 for r in rows), stem)
            else:
                maps = [r["map"] for r in rows]
                need(len(maps)==48 and set(maps[:24])==set(maps[24:])==train
                     and (order is None or order==maps), f"Unpaired training order {stem}")
                order = maps
                for i,r in enumerate(rows):
                    need(int(r["batch"])==i and int(r["transitions"])==2560 and
                         int(r["updates"])==40 and int(r["blocks"])>=1, stem)
                    for b in range(int(r["blocks"])):
                        filename = f"starts/phase2-{maps[i]}-seed{seed}-batch{i}-block{b}.txt"
                        need(filename in frozen, f"Missing {filename}")
    report(out, check=True)
    print("Verified 100 models, training schedules, equal RL budgets and all 240,000 test episodes.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=ROOT/"runs/phase2")
    verify(cli.parse_args().dir)
