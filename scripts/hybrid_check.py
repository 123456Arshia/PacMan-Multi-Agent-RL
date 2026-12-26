"""Audit the frozen CUDA hybrid study using only the Python standard library.

Checks the training inputs, device records, training budget and provenance of each
merged evaluation row. Run hybrid_report.py separately for outcome analysis.
"""
import argparse
import csv
import hashlib
import json
import math
import pickletools
import re
import sys
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from phase2_maps import distances, layout

ARCHIVE = ROOT / "results/phase2"
SEEDS = range(10)
COUNTS = {"gnn_warm_hybrid": 16426, "gnn_warm_qr": 10816, "gnn_warm_flow": 10816}
TABLES = {"test_episodes.csv", "test_g4.csv", "forecasts.csv"}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(folder, filename="SHA256SUMS"):
    files = {}
    for line in (folder / filename).read_text().splitlines():
        digest, name = line.split("  ", 1)
        need(name not in files and re.fullmatch("[0-9a-f]{64}", digest)
             and folder in (folder / name).resolve().parents, f"Invalid entry {name} in {filename}")
        files[name] = digest
    return files


def rows(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        data = list(reader)
    need(len(names) == len(set(names)) and all(None not in r and None not in r.values()
                                               for r in data), f"Malformed CSV {path}")
    return data


def checkpoint(path, policy, seed, run_sha, log_sha):
    # Inspect the metadata in torch.save archives without executing any pickle.
    with ZipFile(path) as archive:
        name, = (n for n in archive.namelist() if n.endswith("/data.pkl"))
        tokens = [v for op, v, _ in pickletools.genops(archive.read(name))
                  if op.name not in {"BINPUT", "LONG_BINPUT", "MEMOIZE", "FRAME"}]
        for key, value in {"seed": seed, "policy": policy, "run": run_sha, "log_sha": log_sha}.items():
            need(tokens.count(key) == 1 and tokens[tokens.index(key)+1] == value,
                 f"Incorrect checkpoint {key} in {path}")
        if policy in COUNTS:
            need(any(isinstance(t, str) and re.fullmatch(r"cuda(:\d+)?", t) for t in tokens)
                 and "cpu" not in tokens, f"Missing CUDA tensor evidence in {path}")
            # FP32 weights plus the hybrid discounts or flow's fixed base particles.
            buffers = {"gnn_warm_hybrid": 100, "gnn_warm_flow": 16}.get(policy, 0)
            size = sum(r.file_size for r in archive.infolist() if "/data/" in r.filename)
            need(size == 4*(COUNTS[policy]+buffers), f"Wrong checkpoint size {path}")


def inputs(run, old, prior):
    need(run["smoke"] is False and run["policies"] == list(COUNTS)
         and run["parameter_counts"] == COUNTS and run["seeds"] == list(SEEDS)
         and run["epochs"] == 0 and run["teacher_epochs"] == 8 and run["teacher_policy"] == "gnn_il"
         and run["batches"] == 48 and run["transitions_per_batch"] == 2560, "Wrong hybrid design")
    need(run["device"] == "cuda" and isinstance(run["gpu"], str) and run["gpu"].strip()
         and run["cuda"] and run["torch"] and run["cublas"] in (":4096:8", ":16:8"),
         "Missing CUDA runtime evidence")
    source = run["source"]
    for name, digest in source.items():
        path = (ROOT / name).resolve()
        need(ROOT in path.parents and sha(path) == digest, f"Changed study input {name}")
    base = json.loads((ARCHIVE / "run.json").read_text())
    required = {"maps/hybrid/SHA256SUMS", "scripts/hybrid_maps.py", "scripts/phase2_maps.py",
                "results/flow/PROTOCOL.md", "results/hybrid/PROTOCOL.md",
                "python/flow_study/__init__.py", "python/flow_study/model.py", "python/flow_study/run.py",
                "python/hybrid_study/__init__.py", "python/hybrid_study/learner.py",
                "python/hybrid_study/model.py", "python/hybrid_study/run.py"}
    need(required <= source.keys() and source.get("results/phase2/frozen.json") == old["frozen.json"]
         and base["source"].items() <= source.items() and base["epochs"] == 8
         and base["seeds"] == list(SEEDS), "Incorrect or missing source records")

    def reference(name, teacher=False):
        need(prior[name] == old[name] == sha(ARCHIVE / name), f"Changed Phase 2 input {name}")
        if teacher:
            need(source.get("results/phase2/" + name) == prior[name], f"Missing teacher input {name}")

    reference("run.json", True)
    training = {}
    for line in (ROOT / "maps/e3/imit_train_set.txt").read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            maze, _, opponent = line.split()
            need(opponent == "P5" and maze in source, f"Unexpected training map {maze}")
            training[Path(maze).stem] = ROOT / maze
    need(len(training) == 24, "Incorrect training layout count")
    schedules = {}
    for seed in SEEDS:
        model, log = f"models/gnn_il_s{seed}.pt", f"train/gnn_il_s{seed}.csv"
        reference(model, True)
        reference(log, True)
        checkpoint(ARCHIVE / model, "gnn_il", seed, prior["run.json"], prior[log])
        teacher = rows(ARCHIVE / log)
        need(len(teacher) == 8 and all(int(r["epoch"]) == i and int(r["states"]) == 85997
             and int(r["seed"]) == seed and r["policy"] == "gnn_il"
             and math.isfinite(float(r["loss"])) for i, r in enumerate(teacher, 1)),
             f"Incorrect teacher log {log}")
        control = f"train/gnn_qr_s{seed}.csv"
        reference(control)
        maps = [r["map"] for r in rows(ARCHIVE / control)]
        need(len(maps) == 48 and set(maps[:24]) == set(maps[24:]) == set(training),
             f"Incorrect training layout schedule {control}")
        schedules[seed] = maps
    return training, schedules


@lru_cache(maxsize=24)
def positions(maze):
    graph = layout(maze)
    return sorted(graph), {p: distances(graph, p) for p in graph}


def start_digest(maze, key, offset):
    """Independently reproduce the stream in src/sim/rng.cpp and pm_starts."""
    cells, distance = positions(maze)
    mask, gamma = (1 << 64)-1, 0x9e3779b97f4a7c15

    def mix(x):
        z = (x + gamma) & mask
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & mask
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & mask
        return z ^ (z >> 31)

    def draw(state):
        while True:
            value = mix(state) * len(cells)
            state = (state + gamma) & mask
            if (value & mask) >= (1 << 64) % len(cells):
                yield cells[value >> 64]

    h = 0xcbf29ce484222325
    for c in key.encode():
        h = ((h ^ c)*0x100000001b3) & mask
    lines = [f"# map {maze.stem} sha256 {sha(maze)}", "# k 2",
             f"# purpose protocol R, stream {key} seed 0 index draw, k=2, 32 starts, pm_starts --map"]
    for i in range(32):
        rng = draw(mix(mix(mix(h)) ^ i))
        while True:
            p, a, b = next(rng), next(rng), next(rng)
            if min(distance[p][a], distance[p][b]) >= 8:
                lines.append(" ".join(map(str, [offset+i, *p, *a, *b])))
                break
    return hashlib.sha256(("\n".join(lines)+"\n").encode()).hexdigest()


def training_runs(out, frozen, training, schedules, prior, old):
    expected = {"run.json"}
    for seed, maps in schedules.items():
        for policy in COUNTS:
            stem = f"{policy}_s{seed}"
            log, model = f"train/{stem}.csv", f"models/{stem}.pt"
            need({log, model} <= frozen.keys(), f"Missing frozen run {stem}")
            expected.update((log, model))
            checkpoint(out / model, policy, seed, frozen["run.json"], frozen[log])
            batches = rows(out / log)
            need(len(batches) == 48, f"Incomplete log {log}")
            peak = 0
            for i, r in enumerate(batches):
                blocks = int(r["blocks"])
                need(r["policy"] == policy and int(r["seed"]) == seed and int(r["batch"]) == i
                     and r["map"] == maps[i] and float(r["epsilon"]) == max(.03, .35 - .32*i/36)
                     and int(r["updates"]) == 40 and int(r["transitions"]) == 2560
                     and 1 <= blocks <= 80 and 0 <= int(r["captures"]) <= 32*blocks
                     and math.isfinite(float(r["loss"])) and r["device"] == "cuda"
                     and int(r["peak_cuda_bytes"]) >= max(1, peak), f"Invalid CUDA batch {stem} {i}")
                peak = int(r["peak_cuda_bytes"])
                for b in range(blocks):
                    key = f"phase2-{maps[i]}-seed{seed}-batch{i}-block{b}"
                    name = f"starts/{key}.txt"
                    if name in expected:
                        continue
                    expected.add(name)
                    offset = 2_000_000 + ((seed*48+i)*128+b)*32
                    need(frozen.get(name) == start_digest(training[maps[i]], key, offset),
                         f"Missing or invalid start block {name}")
                    if b == 0 or name in prior:
                        need(frozen[name] == prior[name] == old[name] == sha(ARCHIVE / name),
                             f"Different Phase 2 start stream {name}")
    need(expected == frozen.keys(), "Unexpected frozen training artifacts")


def shards(out, maps, frozen_sha):
    baselines = rows(out / "test_g4.csv")
    need(len(baselines) == len(maps), "Incomplete G4 metadata")
    meta = {}
    for name, baseline in zip(maps, baselines):
        record = json.loads((out / "eval" / f"{name}.json").read_text())
        need(record["device"] == "cuda" and record["frozen"] == frozen_sha
             and record["g4"]["map"] == name and record["g4"]["episodes"] == 200
             and baseline == {k: str(v) for k, v in record["g4"].items()},
             f"Device, frozen inputs or G4 mismatch for {name}")
        meta[name] = record

    # merge() removes only the headers after the first shard. Restore that exact
    # header before hashing each map's contiguous block of original CSV bytes.
    for table, field in (("test_episodes.csv", "episodes_sha"), ("forecasts.csv", "forecasts_sha")):
        with (out / table).open("rb") as f:
            header = f.readline()
            need(header.startswith(b"map,seed,policy,start_id,"), f"Incorrect header {table}")
            for name in maps:
                digest = hashlib.sha256(header)
                for seed in SEEDS:
                    for policy in COUNTS:
                        prefix = f"{name},{seed},{policy},".encode()
                        for i in range(200):
                            line = f.readline()
                            need(line.startswith(prefix + str(i).encode() + b","),
                                 f"Incorrect row order or coverage in {table} on {name}")
                            digest.update(line)
                need(digest.hexdigest() == meta[name][field], f"Shard digest mismatch {table} {name}")
            need(not f.read(1), f"Trailing rows in {table}")


def verify(directory):
    out = Path(directory).resolve()
    files = manifest(out)
    for name, digest in files.items():
        need(sha(out / name) == digest, f"Corrupt hybrid file {name}")
    frozen = json.loads((out / "frozen.json").read_text())
    run = json.loads((out / "run.json").read_text())
    old = manifest(ARCHIVE)
    prior = json.loads((ARCHIVE / "frozen.json").read_text())
    maps = [Path(line.split()[0]).stem for line in (ROOT / "maps/hybrid/test_set.txt").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    need(len(set(maps)) == len(maps) == 12, "Expected 12 distinct hybrid layouts")
    raw = TABLES | {"frozen.json"} | {f"eval/{m}.json" for m in maps}
    need(files.keys() == frozen.keys() | raw and not raw.intersection(frozen)
         and frozen.items() <= files.items(), "Missing or inconsistent archive hashes")
    training, schedules = inputs(run, old, prior)
    for name, digest in manifest(ROOT, "maps/hybrid/SHA256SUMS").items():
        need(sha(ROOT / name) == digest, f"Changed hybrid map asset {name}")
    training_runs(out, frozen, training, schedules, prior, old)
    shards(out, maps, files["frozen.json"])
    print(f"Verified CUDA records on {run['gpu']} with CUDA {run['cuda']}. "
          "Ten teachers, 30 checkpoints, matched schedules, 122,880 transitions and "
          "1,920 updates per model. All 24 reconstructed shard digests match.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=ROOT / "results/hybrid")
    verify(cli.parse_args().dir)
