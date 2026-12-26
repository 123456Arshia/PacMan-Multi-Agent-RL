"""Verify the flow archive and matched training design using only the standard library.

Run flow_report.py and flow_forecasts.py separately to check episode and forecast data.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/phase2"
SEEDS = range(10)
POLICIES = ("gnn_flow", "gnn_warm_flow")
RAW = {"frozen.json", "test_episodes.csv", "test_g4.csv", "forecasts.csv"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(folder):
    hashes = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        need(name not in hashes and folder in (folder / name).resolve().parents,
             f"Duplicate or unsafe hash entry {name}")
        hashes[name] = digest
    return hashes


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(out):
    out = Path(out).resolve()
    hashes = manifest(out)
    for name, digest in hashes.items():
        need(sha(out / name) == digest, f"Corrupt flow output {name}")
    frozen = json.loads((out / "frozen.json").read_text())
    need(hashes.keys() == frozen.keys() | RAW and not RAW.intersection(frozen)
         and all(hashes[k] == v for k, v in frozen.items()), "Incomplete or changed frozen artifacts")

    run = json.loads((out / "run.json").read_text())
    need(run["seeds"] == list(SEEDS) and run["policies"] == list(POLICIES) and not run["smoke"]
         and run["epochs"] == 0 and run["teacher_epochs"] == 8 and run["teacher_policy"] == "gnn_il"
         and run["batches"] == 48 and run["transitions_per_batch"] == 2560, "Wrong flow design")
    source = run["source"]
    for name, digest in source.items():
        path = (ROOT / name).resolve()
        need(ROOT in path.parents and sha(path) == digest, f"Changed flow input {name}")
    required = {"scripts/phase2_maps.py", "results/flow/PROTOCOL.md", "results/phase2/frozen.json",
                "python/flow_study/__init__.py", "python/flow_study/model.py", "python/flow_study/run.py"}
    old = manifest(ARCHIVE)
    prior = json.loads((ARCHIVE / "frozen.json").read_text())
    base = json.loads((ARCHIVE / "run.json").read_text())
    need(required <= source.keys() and old["frozen.json"] == source["results/phase2/frozen.json"]
         and base["source"].items() <= source.items(), "Mismatch with Phase 2 source manifest")

    def reference(name, teacher=False):
        digest = sha(ARCHIVE / name)
        need(digest == prior[name] == old[name], f"Phase 2 reference changed in {name}")
        if teacher:
            need(source.get("results/phase2/" + name) == digest, f"Missing teacher input {name}")

    reference("run.json", teacher=True)
    train = {Path(s.split()[0]).stem for s in (ROOT / "maps/e3/imit_train_set.txt").read_text().splitlines()
             if s.strip() and not s.lstrip().startswith("#")}
    expected = {"run.json"}
    for seed in SEEDS:
        log = f"train/gnn_il_s{seed}.csv"
        reference(log, teacher=True)
        reference(f"models/gnn_il_s{seed}.pt", teacher=True)
        teacher = rows(ARCHIVE / log)
        need(len(teacher) == 8 and all(int(r["epoch"]) == i and int(r["seed"]) == seed
             and r["policy"] == "gnn_il" and int(r["states"]) == 85997
             for i, r in enumerate(teacher, 1)), f"Invalid teacher log {log}")
        control = f"train/gnn_qr_s{seed}.csv"
        reference(control)
        schedule = rows(ARCHIVE / control)
        maps = [r["map"] for r in schedule]
        need(len(maps) == 48 and len(train) == 24 and set(maps[:24]) == set(maps[24:]) == train,
             f"Incorrect Phase 2 training split in {control}")
        for policy in POLICIES:
            stem = f"{policy}_s{seed}"
            log, checkpoint = f"train/{stem}.csv", f"models/{stem}.pt"
            expected.update((log, checkpoint))
            need({log, checkpoint} <= frozen.keys(), f"Missing flow run {stem}")
            batches = rows(out / log)
            need(len(batches) == 48, f"Incomplete flow log {log}")
            for i, (r, ref) in enumerate(zip(batches, schedule)):
                blocks = int(r["blocks"])
                need(r["policy"] == policy and int(r["seed"]) == int(ref["seed"]) == seed
                     and int(r["batch"]) == int(ref["batch"]) == i and r["map"] == maps[i]
                     and float(r["epsilon"]) == float(ref["epsilon"]) == max(.03, .35 - .32*i/36)
                     and int(r["updates"]) == int(ref["updates"]) == 40
                     and int(r["transitions"]) == int(ref["transitions"]) == 2560
                     and 1 <= blocks <= 80 and math.isfinite(float(r["loss"])),
                     f"Unmatched training batch {stem} at {i}")
                for b in range(blocks):
                    key = f"phase2-{maps[i]}-seed{seed}-batch{i}-block{b}"
                    name = f"starts/{key}.txt"
                    if name in expected:
                        continue
                    expected.add(name)
                    need(name in frozen, f"Missing start stream {name}")
                    if b == 0 or name in prior:
                        reference(name)
                        need(prior[name] == frozen[name], f"Unpaired start stream {name}")
                    else:
                        # A faster policy can consume more blocks than any Phase 2 controller.
                        lines = (out / name).read_text().splitlines()
                        offset = 2_000_000 + ((seed * 48 + i) * 128 + b) * 32
                        need(len(lines) == 35 and f"stream {key} " in lines[2] and
                             all(len(s.split()) == 7 and int(s.split()[0]) == offset+j
                                 for j, s in enumerate(lines[3:])), f"Invalid extra start block {name}")
    need(expected == frozen.keys(), "Unexpected or missing frozen artifacts")
    print("Verified raw hashes, 10 imitation teachers, 20 flow checkpoints and matched training "
          "with 122,880 transitions and 1,920 updates per model.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=ROOT / "results/flow")
    verify(cli.parse_args().dir)
