"""Paired ten-seed study. Run as python -m pursuit.phase2 from the repository root."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import _engine
from . import data, train
from .compare_eval import CachedGraph
from .evaluate import play, verify_g4, reference_rows
from .gnn import GNNImitation
from .policy import Graph, Controller, PENALTY, network
from .rl import BASE_RL, Learner, make_q
from .rl_train import collect, environment, Replay, start_batch

ROOT = data.ROOT
SEEDS = tuple(range(10))
PREFIXES = ("", "gnn_")
POLICIES = tuple(prefix + alg for prefix in PREFIXES for alg in ("il", *BASE_RL))
TRANSITIONS = 2560
BATCHES = 48
SPLIT = ROOT / "maps/phase2"
OUT = ROOT / "runs/phase2"
SMOKE = ROOT / "runs/phase2_smoke"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def signature(smoke):
    files = [ROOT / "results/phase2/PROTOCOL.md", ROOT / "maps/e3/imit_train_set.txt",
             *sorted((ROOT / "python/pursuit").glob("*.py")),
             ROOT / "python/pursuit/_engine.pyx", *sorted((ROOT / "src/sim").glob("*.*")),
             *sorted((ROOT / "src/exact").glob("*.*")), ROOT / "src/app/pm_starts.cpp",
             ROOT / "src/app/pm_oracle.cpp"]
    for m, s in data.layouts("train"):
        files.extend([m, s, ROOT / f"configs/p5_{m.stem}.txt"])
    if not smoke:
        files.append(SPLIT / "SHA256SUMS")
    return dict(smoke=smoke, python=sys.version, numpy=np.__version__, torch=str(torch.__version__),
                platform=platform.system(), machine=platform.machine(), seeds=[0] if smoke else list(SEEDS),
                policies=list(POLICIES), batches=1 if smoke else BATCHES,
                transitions_per_batch=128 if smoke else TRANSITIONS,
                epochs=1 if smoke else train.EPOCHS, source={str(p.relative_to(ROOT)):digest(p) for p in files})


def setup(smoke):
    out = SMOKE if smoke else OUT
    for sub in ("starts", "models", "train", "eval"):
        (out / sub).mkdir(exist_ok=True, parents=True)
    if not smoke:
        subprocess.run([sys.executable, ROOT / "scripts/phase2_maps.py", "--check"], check=True)
    run = signature(smoke)
    path = out / "run.json"
    if path.exists() and json.loads(path.read_text()) != run:
        raise RuntimeError(f"Run inputs changed. Move {out} to a separate archive before restarting.")
    write_json(path, run)
    return out


def schedule(seed):
    files = [m for m, _ in data.layouts("train")]
    rng = np.random.default_rng([seed, 341])
    return [files[i] for _ in range(2) for i in rng.permutation(len(files))]


def prepare_training(out):
    # Build labels on the training split only. Share the encoded tensors read-only.
    path = out / "examples.pt"
    checksum = out / "examples.sha256"
    if path.exists() and checksum.exists() and digest(path) == checksum.read_text().strip():
        return
    data.prepare(("train",))
    x, regret = train.training_data()
    if len(x) != 85997:
        raise RuntimeError(f"Training example count changed to {len(x)}")
    torch.save((x, regret), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    checksum.write_text(digest(path) + "\n")


def init_worker():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def checkpoint(out, seed, name):
    return out / "models" / f"{name}_s{seed}.pt"


def save_model(out, seed, name, model, log):
    path = checkpoint(out, seed, name)
    if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ArithmeticError(f"Nonfinite weights for {path}")
    write_csv(out / "train" / f"{path.stem}.csv", log)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(seed=seed, policy=name, state=model.state_dict(), run=digest(out/"run.json"),
                    log_sha=digest(out/"train"/f"{path.stem}.csv")), tmp)
    tmp.replace(path)


def read_model(out, seed, name):
    path = checkpoint(out, seed, name)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if (obj["seed"], obj["policy"], obj["run"], obj["log_sha"]) != (
            seed, name, digest(out/"run.json"), digest(out/"train"/f"{path.stem}.csv")):
        raise ValueError(f"Checkpoint metadata mismatch in {path}")
    model = (GNNImitation() if name.startswith("gnn_") else network(43)) if name.endswith("il") else make_q(name)
    model.load_state_dict(obj["state"])
    return model.eval()


def train_rl(out, seed, name, teacher, smoke):
    torch.manual_seed(seed)
    agent = Learner(name, teacher if "warm_" in name else None)
    replay = Replay(256 if smoke else 16384)
    stream = np.random.default_rng([seed, 712])
    log = []
    n = 128 if smoke else TRANSITIONS
    for i, maze in enumerate(schedule(seed)[:1 if smoke else BATCHES]):
        engine, graph = environment(maze)
        epsilon = max(0.03, 0.35 - 0.32*i/(.75*BATCHES))
        rng = np.random.default_rng([seed, i, 151])
        target = (i+1)*n
        block, wins = 0, 0
        while replay.total < target:
            starts = start_batch(maze, seed, i, phase2_dir=out, block=block)
            wins += collect(engine, graph, starts, agent.online, replay, epsilon, rng,
                            max_steps=target-replay.total)
            block += 1
        if replay.total != target:
            raise AssertionError("Interaction budget exceeded")
        losses = [agent.update(*replay.sample(stream)) for _ in range(n//64)]
        if not np.isfinite(losses).all():
            raise ArithmeticError("Nonfinite training loss")
        log.append(dict(seed=seed, policy=name, batch=i, map=maze.stem, epsilon=epsilon, blocks=block,
                        captures=wins, transitions=n, updates=len(losses), loss=float(np.mean(losses))))
    save_model(out, seed, name, agent.online, log)


def train_seed(task):
    out, seed, smoke = task
    x, regret = torch.load(out / "examples.pt", mmap=True, weights_only=True, map_location="cpu")
    if smoke:
        x, regret = x[:512], regret[:512]
    for prefix, factory in zip(PREFIXES, (network, GNNImitation)):
        name = prefix+"il"
        if not checkpoint(out, seed, name).exists():
            with contextlib.redirect_stdout(io.StringIO()):
                teacher, history = train.fit_model(x, regret, seed, factory, 1 if smoke else train.EPOCHS)
            rows = [dict(seed=s, policy=name, epoch=e, states=n, lr=lr, loss=loss)
                    for s, e, n, lr, loss in history]
            save_model(out, seed, name, teacher, rows)
        teacher = read_model(out, seed, name)
        for alg in BASE_RL:
            name = prefix + alg
            if not checkpoint(out, seed, name).exists():
                train_rl(out, seed, name, teacher, smoke)
            read_model(out, seed, name)
    return f"seed {seed} · 10 models"


def freeze(out, seeds, smoke):
    files = [out/"run.json", out/"examples.sha256"]
    for seed in seeds:
        expected = schedule(seed)[:1 if smoke else BATCHES]
        for policy in POLICIES:
            path = checkpoint(out, seed, policy)
            read_model(out, seed, policy)
            log = out/"train"/f"{path.stem}.csv"
            with log.open() as f:
                rows = list(csv.DictReader(f))
            if any(row["policy"] != policy or int(row["seed"]) != seed or
                   not np.isfinite(float(row["loss"])) for row in rows):
                raise ValueError(f"Inconsistent log {log}")
            if policy.endswith("il"):
                if len(rows) != (1 if smoke else 8) or any(
                        int(r["states"]) != (512 if smoke else 85997) for r in rows):
                    raise ValueError(f"Incomplete imitation run {log}")
            else:
                n = 128 if smoke else TRANSITIONS
                if [r["map"] for r in rows] != [m.stem for m in expected] or any(
                        int(r["transitions"]) != n or int(r["updates"]) != n//64 for r in rows):
                    raise ValueError(f"Unmatched budget in {log}")
            files.extend([path, log])
    files.extend(sorted((out/"starts").glob("*.txt")))
    manifest = {str(f.relative_to(out)):digest(f) for f in files}
    p = out/"frozen.json"
    if p.exists() and json.loads(p.read_text()) != manifest:
        raise ValueError("Frozen training artifacts changed")
    write_json(p, manifest)
    return digest(p)


def test_layouts(smoke):
    if smoke:
        return data.layouts("val")[:1]
    maps = []
    for line in (SPLIT/"test_set.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        m, starts, opponent = line.split()
        if opponent != "P5" or (ROOT/m).parent != SPLIT/"test":
            raise ValueError("Unexpected held-out split")
        maps.append((ROOT/m, ROOT/starts))
    if len(set(m.stem for m, _ in maps)) != 12:
        raise ValueError("Wrong number of held-out maps")
    return maps


def g4_run(engine, starts):
    rows = engine.reset(starts)
    if not np.array_equal(rows[:,0], np.arange(200)):
        raise ValueError("Expected 200 ordered starts")
    wins = steps = losses = 0
    while len(rows):
        steps += len(rows)
        rows, won, lost = engine.step(None)
        wins += len(won)
        losses += len(lost)
    if wins + losses != 200:
        raise ValueError("Incomplete G4 replay")
    return wins, steps


def evaluate_map(task):
    out, maze, starts, seeds, smoke, frozen = task
    shard = out / "eval" / f"{maze.stem}.csv"
    meta = shard.with_suffix(".json")
    if meta.exists() and shard.exists():
        prior = json.loads(meta.read_text())
        if prior["frozen"] == frozen and prior["episodes_sha"] == digest(shard):
            return f"{maze.stem} · verified cached episodes"
    data.CACHE.mkdir(exist_ok=True, parents=True)
    # Build the P5 audit table for this map. Only the post-episode auditor reads it.
    oracle_file = out/"eval"/f"{maze.stem}.oracle"
    cmd = [ROOT/"build/imit/src/app/pm_oracle", "--map", maze, "--cache", data.CACHE,
           "--threads", "1", "--labels", "p5", "--starts", starts, "--starts-out",
           oracle_file, "--opponents", "P5", "--eval-seed", "0"]
    subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    if not smoke:
        with (SPLIT/"oracle"/f"{maze.stem}.csv").open() as src, oracle_file.open() as fresh:
            if list(csv.DictReader(src)) != list(csv.DictReader(fresh)):
                raise ValueError("Reference oracle replay changed")
    engine = _engine.Layout(maze)
    graph = CachedGraph(Graph(*engine.graph()))
    wins, steps = g4_run(engine, starts)
    if smoke:
        verify_g4(engine, starts, reference_rows("G4", "val")[maze.stem])
    rows = []
    for seed in seeds:
        for policy in POLICIES:
            model = read_model(out, seed, policy)
            penalty = PENALTY if policy.endswith("il") else 0.
            episodes = play(engine, starts, Controller(graph, model, penalty))
            rows.extend(dict(map=maze.stem, seed=seed, policy=policy, **r) for r in episodes)
    write_csv(shard, rows)
    write_json(meta, dict(frozen=frozen, episodes_sha=digest(shard),
                          g4=dict(map=maze.stem, captures=wins, episodes=200, steps=steps)))
    return f"{maze.stem} · {len(rows):,} episodes"


def merge(out, maps, seeds, smoke, frozen):
    from . import phase2_report as stats
    g4 = []
    tmp = out/"merged.tmp"
    with tmp.open("wb") as stream:
        for maze, _ in maps:
            path = out/"eval"/f"{maze.stem}.csv"
            meta = json.loads(path.with_suffix(".json").read_text())
            if meta["frozen"] != frozen or meta["episodes_sha"] != digest(path):
                raise ValueError("Stale evaluation shard")
            with path.open("rb") as f:
                if g4:
                    f.readline()
                shutil.copyfileobj(f, stream)
            g4.append(meta["g4"])
    tmp.replace(out/"test_episodes.csv")
    write_csv(out/"test_g4.csv", g4)
    if smoke:
        stats.analyze(out, [m.stem for m, _ in maps], seeds=seeds, policies=POLICIES)
        print("Smoke check passed on an original validation layout. No test scores produced.")
    else:
        stats.report(out)
        stats.report(out, check=True)
        print((out/"REPORT.md").read_text().split("## Paired")[0], flush=True)
    files = [*out.glob("*.csv"), *out.glob("*.json"), *out.glob("*.md"), out/"examples.sha256"]
    for key in ("models", "train", "starts"):
        files.extend(p for p in (out/key).glob("*") if p.is_file())
    (out/"SHA256SUMS").write_text("".join(
        f"{digest(f)}  {f.relative_to(out)}\n" for f in sorted(files)))


def parallel(fn, tasks, jobs):
    start = monotonic()
    with ProcessPoolExecutor(max_workers=min(jobs, len(tasks)), initializer=init_worker,
                             mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(fn, t) for t in tasks]
        for i, item in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(tasks)}] {item.result()} · {monotonic()-start:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "train", "evaluate", "all"), default="all")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    init_worker()
    smoke = args.mode == "smoke"
    out = setup(smoke)
    seeds = (0,) if smoke else SEEDS
    if args.mode != "evaluate":
        prepare_training(out)
        print("Training seeds", seeds, flush=True)
        parallel(train_seed, [(out, seed, smoke) for seed in seeds], args.jobs)
    frozen = freeze(out, seeds, smoke)
    print("Frozen", len(seeds)*len(POLICIES), "models", frozen, flush=True)
    if args.mode != "train":
        maps = test_layouts(smoke)
        parallel(evaluate_map, [(out, m, f, seeds, smoke, frozen) for m,f in maps], args.jobs)
        if frozen != freeze(out, seeds, smoke):
            raise ValueError("Training artifacts changed during evaluation")
        merge(out, maps, seeds, smoke, frozen)


if __name__ == "__main__":
    main()
