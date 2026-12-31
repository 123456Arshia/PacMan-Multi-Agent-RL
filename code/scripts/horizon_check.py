"""Audit the CUDA horizon archive without loading PyTorch or running a learner.

After prepare.py and fetch_forecasts.py --study horizon, run this from code/.
Reconstruct the original training inputs and all 24 per-map digests offline.
Use horizon_report.py separately for outcome analysis.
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

HYBRIDS = ("base", "clock", "nstep", "imitate", "priority", "calibrate", "mask",
           "clock_il", "horizon_il", "full")
CLOCK = {"clock", "clock_il", "horizon_il", "full"}
COUNTS = {p: 16554 if p in CLOCK else 16426 for p in HYBRIDS}
COUNTS.update(qr=10816, flow=10816)
TABLES = {"test_episodes.csv", "test_g4.csv", "forecasts.f32"}
STARTS = 200


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(folder, expected, filename="SHA256SUMS"):
    path = folder / filename
    need(sha(path) == expected, f"Changed archive manifest {path}")
    files = {}
    for line in path.read_text().splitlines():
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


# The two original result manifests anchor the audit independently of any
# local files or Git history. The map manifest is pinned in the horizon run.
HORIZON_SHA = "bfda990e39a96619542f3356090e141ff97c1a096adb60d50927661d7c639161"
PHASE2_SHA = "b13dbd103cffcad7fac92a5ecffdb925c504bec1c395887fe3ee294d797e81ff"
REVISIONS_SHA = "95ca549118ee09f8ef13993a74040961eadfb782cb7feb4f06418022a7862547"

# Reverse only the reviewed guard changes in memory. Each tuple replaces
# lines[start:stop] of the pinned revised source with the original bytes.
ORIGINAL_LINES = {
    "src/sim/game.cpp": [(62, 65, b""), (77, 78, b"")],
    "src/sim/startset.cpp": [
        (35, 39, b'                if (!(ls >> s.k)) fail("bad k line");\n'),
        (70, 70, b'    if (s.k < 1 || s.k > kMaxGhosts) throw std::runtime_error(path + ": k out of range");\n'),
        (78, 79, b""),
    ],
    "python/flow_study/run.py": [(41, 46, b""), (48, 51, b"")],
}


def verify_sources(source):
    record = ROOT / "results/source_revisions.json"
    need(sha(record) == REVISIONS_SHA, "Changed source revision record")
    revisions = json.loads(record.read_text())
    need(revisions.keys() == ORIGINAL_LINES.keys() <= source.keys(), "Incorrect source revisions")
    for name, digest in source.items():
        path = (ROOT / name).resolve()
        need(ROOT in path.parents, f"Invalid study input path {name}")
        if name in ORIGINAL_LINES:
            data = path.read_bytes()
            need(revisions[name] == {"original": digest, "revised": hashlib.sha256(data).hexdigest()},
                 f"Unrecognized source revision {name}")
            lines = data.splitlines(keepends=True)
            for start, stop, original in reversed(ORIGINAL_LINES[name]):
                lines[start:stop] = [original]
            actual = hashlib.sha256(b"".join(lines)).hexdigest()
        else:
            actual = sha(path)
        need(actual == digest, f"Changed study input {name}")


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
            buffers = 100 if policy in HYBRIDS else (16 if policy == "flow" else 0)
            size = sum(r.file_size for r in archive.infolist() if "/data/" in r.filename)
            need(size == 4*(COUNTS[policy]+buffers), f"Wrong checkpoint size {path}")


def inputs(run, old, prior):
    need(run["smoke"] is False and run["policies"] == list(COUNTS)
         and run["parameter_counts"] == COUNTS and run["seeds"] == list(SEEDS)
         and run["epochs"] == 0 and run["teacher_epochs"] == 8 and run["teacher_policy"] == "gnn_il"
         and run["batches"] == 48 and run["transitions_per_batch"] == 2560, "Wrong horizon design")
    need(run["device"] == "cuda" and isinstance(run["gpu"], str) and run["gpu"].strip()
         and run["cuda"] and run["torch"] and run["cublas"] in (":4096:8", ":16:8"),
         "Missing CUDA runtime evidence")
    source = run["source"]
    verify_sources(source)
    base = json.loads((ARCHIVE / "run.json").read_text())
    required = {"maps/hybrid/SHA256SUMS", "scripts/hybrid_maps.py", "scripts/phase2_maps.py",
                "results/flow/PROTOCOL.md", "results/hybrid/PROTOCOL.md",
                "python/flow_study/__init__.py", "python/flow_study/model.py", "python/flow_study/run.py",
                "python/hybrid_study/__init__.py", "python/hybrid_study/learner.py",
                "python/hybrid_study/model.py", "python/hybrid_study/run.py",
                "maps/horizon/SHA256SUMS", "scripts/horizon_maps.py", "results/horizon/PROTOCOL.md",
                "python/horizon_study/model.py", "python/horizon_study/run.py"}
    required.update(str(p.relative_to(ROOT)) for p in (ROOT / "python/horizon_study").glob("*.py"))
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
                    # The compact bundle omits redundant training start files.
                    # Regenerate every block and also verify any local copies.
                    digest = start_digest(training[maps[i]], key, offset)
                    need(frozen.get(name) == digest, f"Missing or invalid start block {name}")
                    # The bundle keeps the first block as a physical example.
                    if seed == i == b == 0 or (out / name).exists():
                        need(sha(out / name) == digest, f"Corrupt horizon file {name}")
                    if b == 0 or name in prior:
                        need(digest == prior[name] == old[name], f"Different Phase 2 start stream {name}")
                        if (ARCHIVE / name).exists():
                            need(sha(ARCHIVE / name) == digest, f"Changed Phase 2 start file {name}")
    need(expected == frozen.keys(), "Unexpected frozen training artifacts")


def shards(out, maps, frozen_sha):
    baselines = rows(out / "test_g4.csv")
    need(len(baselines) == len(maps), "Incomplete G4 metadata")
    meta = {}
    for name, baseline in zip(maps, baselines):
        record = json.loads((out / "eval" / f"{name}.json").read_text())
        need(record["device"] == "cuda" and record["frozen"] == frozen_sha
             and record["g4"]["map"] == name and record["g4"]["episodes"] == STARTS
             and baseline == {k: str(v) for k, v in record["g4"].items()},
             f"Device, frozen inputs or G4 mismatch for {name}")
        meta[name] = record

    # Each map's CSV hash includes its original header. Binary records have no
    # header, with width determined by the corresponding episode's policy.
    with (out / "test_episodes.csv").open("rb") as episodes, (out / "forecasts.f32").open("rb") as raw:
        header = episodes.readline()
        need(header.startswith(b"map,seed,policy,start_id,"), "Unexpected episode header")
        for name in maps:
            csv_hash, forecast_hash = hashlib.sha256(header), hashlib.sha256()
            for seed in SEEDS:
                for policy in COUNTS:
                    prefix = f"{name},{seed},{policy},".encode()
                    for i in range(STARTS):
                        line = episodes.readline()
                        need(line.startswith(prefix + str(i).encode() + b","),
                             f"Episode order or coverage error for {name} {seed} {policy} {i}")
                        csv_hash.update(line)
                    count = STARTS * (101 if policy in HYBRIDS else 16) * 4
                    block = raw.read(count)
                    need(len(block) == count, f"Truncated forecasts for {name} {seed} {policy}")
                    forecast_hash.update(block)
            need(csv_hash.hexdigest() == meta[name]["episodes_sha"], f"Episode hash mismatch {name}")
            need(forecast_hash.hexdigest() == meta[name]["forecasts_sha"],
                 f"Forecast hash mismatch {name}")
        need(not episodes.read(1) and not raw.read(1), "Trailing episodes or forecasts")


def verify(directory):
    out = Path(directory).resolve()
    files = manifest(out, HORIZON_SHA)
    for name, digest in files.items():
        if name.startswith("starts/"):
            continue  # training_runs checks both archived and regenerated bytes.
        need(sha(out / name) == digest, f"Corrupt horizon file {name}")
    frozen = json.loads((out / "frozen.json").read_text())
    run = json.loads((out / "run.json").read_text())
    old = manifest(ARCHIVE, PHASE2_SHA)
    prior = json.loads((ARCHIVE / "frozen.json").read_text())
    maps = [Path(line.split()[0]).stem for line in (ROOT / "maps/horizon/test_set.txt").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    need(len(set(maps)) == len(maps) == 12, "Expected 12 distinct horizon layouts")
    raw = TABLES | {"frozen.json"} | {f"eval/{m}.json" for m in maps}
    need(files.keys() == frozen.keys() | raw and not raw.intersection(frozen)
         and frozen.items() <= files.items(), "Missing or inconsistent archive hashes")
    training, schedules = inputs(run, old, prior)
    map_file = "maps/horizon/SHA256SUMS"
    for name, digest in manifest(ROOT, run["source"][map_file], map_file).items():
        need(sha(ROOT / name) == digest, f"Changed horizon map asset {name}")
    training_runs(out, frozen, training, schedules, prior, old)
    shards(out, maps, files["frozen.json"])
    print(f"Verified CUDA records on {run['gpu']} with CUDA {run['cuda']}. "
          "Ten teachers, 120 checkpoints, matched schedules, 122,880 transitions and "
          "1,920 updates per model. All 24 reconstructed shard digests match.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dir", type=Path, default=ROOT / "results/horizon")
    try:
        verify(cli.parse_args().dir)
    except (OSError, ValueError, KeyError) as error:
        cli.exit(1, f"Horizon audit failed. {error}\n")
