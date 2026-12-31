"""Train and evaluate paired GNN flow policies on the frozen Phase 2 design.

Run python3 -m flow_study.run --mode smoke|train|evaluate|all --jobs N.
Smoke uses one training batch and the first original validation map. The two
full stages can run separately, with an immutable training manifest between them.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys

import numpy as np
import torch

from pursuit import phase2 as p
from pursuit.returns import forecasts
from .model import FlowLearner, FlowQ, POLICIES


ARCHIVE = p.ROOT / "results/phase2"
OUT = p.ROOT / "runs/flow"
SMOKE = p.ROOT / "runs/flow_smoke"
TABLES = ("test_episodes.csv", "forecasts.csv", "test_g4.csv")


def signature(smoke):
    run = p.signature(smoke)
    frozen = json.loads((ARCHIVE / "frozen.json").read_text())
    source = run["source"]
    files = [p.ROOT / "results/flow/PROTOCOL.md", p.ROOT / "scripts/phase2_maps.py",
             ARCHIVE / "frozen.json", *sorted((p.ROOT / "python/flow_study").glob("*.py"))]
    teachers = ["run.json"]
    for seed in run["seeds"]:
        teachers.extend([f"models/gnn_il_s{seed}.pt", f"train/gnn_il_s{seed}.csv"])
    for name in teachers:
        if p.digest(ARCHIVE / name) != frozen[name]:
            raise ValueError(f"Phase 2 teacher provenance mismatch in {name}")
        files.append(ARCHIVE / name)
    prior = json.loads((ARCHIVE / "run.json").read_text())
    # Only the two reviewed input guards may differ from the original simulator.
    # Keep the current digests in the new run and record the comparison itself.
    revisions = p.ROOT / "results/source_revisions.json"
    files.append(revisions)
    reviewed = json.loads(revisions.read_text())
    for name, digest in prior["source"].items():
        if smoke and name == "maps/phase2/SHA256SUMS":
            continue
        if name in ("src/sim/game.cpp", "src/sim/startset.cpp") and reviewed.get(name) == {
                "original": digest, "revised": source.get(name)}:
            continue
        if source.get(name) != digest:
            raise ValueError(f"Phase 2 source changed in {name}")
    source.update({str(f.relative_to(p.ROOT)): p.digest(f) for f in files})
    # No supervised epochs here. Teachers were trained once in Phase 2.
    run.update(policies=list(POLICIES), epochs=0, teacher_epochs=prior["epochs"],
               teacher_policy="gnn_il")
    return run


def setup(smoke, evaluate):
    out = SMOKE if smoke else OUT
    if evaluate and not (out / "frozen.json").is_file():
        raise ValueError("Evaluation requires a frozen training run")
    if not smoke:
        subprocess.run([sys.executable, p.ROOT / "scripts/phase2_maps.py", "--check"], check=True)
    for part in ("models", "train", "starts", "eval"):
        (out / part).mkdir(parents=True, exist_ok=True)
    run = signature(smoke)
    path = out / "run.json"
    if path.exists():
        if json.loads(path.read_text()) != run:
            raise ValueError(f"Run inputs changed. Archive {out} before starting another run.")
    else:
        p.write_json(path, run)
    return out


def load_model(out, seed, policy):
    path = p.checkpoint(out, seed, policy)
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if (obj["seed"], obj["policy"], obj["run"], obj["log_sha"]) != (
            seed, policy, p.digest(out / "run.json"), p.digest(out / "train" / f"{path.stem}.csv")):
        raise ValueError(f"Checkpoint metadata mismatch in {path}")
    model = FlowQ()
    model.load_state_dict(obj["state"])
    if not all(t.isfinite().all() for t in model.state_dict().values()):
        raise ValueError(f"Invalid model weights in {path}")
    return model.eval()


def epsilon(batch):
    return max(.03, .35 - .32 * batch / (.75 * p.BATCHES))


def train_rl(out, seed, policy, teacher, smoke):
    # Mirror Phase 2's independent streams, transition cutoffs and update timing.
    torch.manual_seed(seed)
    agent = FlowLearner(policy, teacher if policy == "gnn_warm_flow" else None)
    replay = p.Replay(256 if smoke else 16384)
    samples = np.random.default_rng([seed, 712])
    n = 128 if smoke else p.TRANSITIONS
    log = []
    for batch, maze in enumerate(p.schedule(seed)[:1 if smoke else p.BATCHES]):
        engine, graph = p.environment(maze)
        rng = np.random.default_rng([seed, batch, 151])
        target = (batch + 1) * n
        block = wins = 0
        while replay.total < target:
            starts = p.start_batch(maze, seed, batch, phase2_dir=out, block=block)
            wins += p.collect(engine, graph, starts, agent.online, replay, epsilon(batch),
                              rng, max_steps=target - replay.total)
            block += 1
        losses = [agent.update(*replay.sample(samples)) for _ in range(n // 64)]
        if replay.total != target or agent.updates != target // 64:
            raise RuntimeError("Unmatched interaction or update budget")
        if not np.isfinite(losses).all():
            raise ArithmeticError("Nonfinite training loss")
        log.append(dict(seed=seed, policy=policy, batch=batch, map=maze.stem,
                        epsilon=epsilon(batch), blocks=block, captures=wins,
                        transitions=n, updates=len(losses), loss=float(np.mean(losses))))
    p.save_model(out, seed, policy, agent.online, log)


def train_seed(task):
    out, seed, smoke = task
    teacher = p.read_model(ARCHIVE, seed, "gnn_il")
    for policy in POLICIES:
        if not p.checkpoint(out, seed, policy).exists():
            train_rl(out, seed, policy, teacher, smoke)
    return f"seed {seed} · {len(POLICIES)} models"


def freeze(out, seeds, smoke):
    """Check per-batch budgets, source identity, and shared Phase 2 start streams."""
    if signature(smoke) != json.loads((out / "run.json").read_text()):
        raise ValueError("Study inputs changed during the run")
    prior = json.loads((ARCHIVE / "frozen.json").read_text())
    files = {out / "run.json"}
    n = 128 if smoke else p.TRANSITIONS
    for seed in seeds:
        schedule = p.schedule(seed)[:1 if smoke else p.BATCHES]
        for policy in POLICIES:
            path = p.checkpoint(out, seed, policy)
            load_model(out, seed, policy)
            log = out / "train" / f"{path.stem}.csv"
            files.update((path, log))
            with log.open() as f:
                rows = list(csv.DictReader(f))
            if [r["map"] for r in rows] != [maze.stem for maze in schedule]:
                raise ValueError(f"Unexpected training schedule in {log}")
            for i, r in enumerate(rows):
                blocks = int(r["blocks"])
                if (int(r["seed"]) != seed or r["policy"] != policy or int(r["batch"]) != i
                        or float(r["epsilon"]) != epsilon(i) or not 1 <= blocks <= n // 32
                        or int(r["transitions"]) != n or int(r["updates"]) != n // 64
                        or not np.isfinite(float(r["loss"]))):
                    raise ValueError(f"Invalid training batch {i} in {log}")
                for block in range(blocks):
                    key = f"starts/phase2-{r['map']}-seed{seed}-batch{i}-block{block}.txt"
                    files.add(out / key)
                    # More captures may require more blocks than prior policies used.
                    if (block == 0 or key in prior) and prior.get(key) != p.digest(out / key):
                        raise ValueError(f"Start stream differs from Phase 2 in {key}")
    manifest = {str(path.relative_to(out)): p.digest(path) for path in sorted(files)}
    path = out / "frozen.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Frozen training artifacts changed")
    else:
        p.write_json(path, manifest)
    return p.digest(path)


def oracle(out, maze, starts, smoke):
    p.data.CACHE.mkdir(parents=True, exist_ok=True)
    path = out / "eval" / f"{maze.stem}.oracle"
    cmd = [p.ROOT / "build/imit/src/app/pm_oracle", "--map", maze, "--cache", p.data.CACHE,
           "--threads", "1", "--labels", "p5", "--starts", starts, "--starts-out", path,
           "--opponents", "P5", "--eval-seed", "0"]
    subprocess.run(cmd, cwd=p.ROOT, check=True, stdout=subprocess.DEVNULL)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not smoke:
        with (p.SPLIT / "oracle" / f"{maze.stem}.csv").open() as f:
            if rows != list(csv.DictReader(f)):
                raise ValueError(f"Reference oracle replay changed for {maze.stem}")
    return {int(r["start_id"]): int(r["T_start"]) for r in rows}


def evaluate_map(task):
    out, maze, starts, seeds, smoke, frozen = task
    folder = out / "eval"
    meta_path = folder / f"{maze.stem}.json"
    shard = folder / f"{maze.stem}.csv"
    predictions = folder / f"{maze.stem}.forecasts.csv"
    if all(f.exists() for f in (meta_path, shard, predictions)):
        prior = json.loads(meta_path.read_text())
        if (prior["frozen"] == frozen and prior["episodes_sha"] == p.digest(shard)
                and prior["forecasts_sha"] == p.digest(predictions)):
            return f"{maze.stem} · verified cached episodes and forecasts"

    times = oracle(out, maze, starts, smoke)
    engine = p._engine.Layout(maze)
    graph = p.Graph(*engine.graph())
    cached = p.CachedGraph(graph)
    wins, steps = p.g4_run(engine, starts)
    if smoke:
        p.verify_g4(engine, starts, p.reference_rows("G4", "val")[maze.stem])
    episodes, samples = [], []
    for seed in seeds:
        for policy in POLICIES:
            model = load_model(out, seed, policy)
            initial = engine.reset(starts)
            if not np.array_equal(initial[:, 0], np.arange(200)):
                raise ValueError("Expected consecutive start IDs")
            z = forecasts(model, graph, initial[:, 1:])
            rows = p.play(engine, starts, p.Controller(cached, model, penalty=0.))
            if z.shape != (200, 16) or not np.isfinite(z).all() or len(rows) != 200:
                raise ValueError(f"Incomplete predictions or episodes on {maze.stem}")
            info = dict(map=maze.stem, seed=seed, policy=policy)
            for i, row in enumerate(rows):
                if row["start_id"] != i or row["initial_T"] != times[i] or row["switches"]:
                    raise ValueError(f"Invalid episode on {maze.stem} start {i}")
                episodes.append(dict(**info, **row))
                samples.append(dict(**info, start_id=i,
                                    **{f"z{j}": float(v) for j, v in enumerate(z[i])}))
    p.write_csv(shard, episodes)
    p.write_csv(predictions, samples)
    p.write_json(meta_path, dict(frozen=frozen, episodes_sha=p.digest(shard),
                                 forecasts_sha=p.digest(predictions),
                                 g4=dict(map=maze.stem, captures=wins, episodes=200, steps=steps)))
    return f"{maze.stem} · {len(episodes):,} paired episodes and forecasts"


def merge(out, maps, frozen, smoke):
    g4 = []
    for table, suffix, key in (("test_episodes.csv", ".csv", "episodes_sha"),
                               ("forecasts.csv", ".forecasts.csv", "forecasts_sha")):
        tmp = out / f"{table}.tmp"
        with tmp.open("wb") as dest:
            for i, (maze, _) in enumerate(maps):
                src = out / "eval" / (maze.stem + suffix)
                meta = json.loads((out / "eval" / f"{maze.stem}.json").read_text())
                if meta["frozen"] != frozen or meta[key] != p.digest(src):
                    raise ValueError(f"Invalid evaluation shard {src}")
                if key == "episodes_sha":
                    g4.append(meta["g4"])
                with src.open("rb") as stream:
                    if i:
                        stream.readline()
                    shutil.copyfileobj(stream, dest)
        tmp.replace(out / table)
    if not smoke:
        with (ARCHIVE / "test_g4.csv").open() as f:
            if list(csv.DictReader(f)) != [{k: str(v) for k, v in row.items()} for row in g4]:
                raise ValueError("G4 replay differs from Phase 2")
    p.write_csv(out / "test_g4.csv", g4)
    hashes = json.loads((out / "frozen.json").read_text())
    hashes["frozen.json"] = frozen
    hashes.update({table: p.digest(out / table) for table in TABLES})
    tmp = out / "SHA256SUMS.tmp"
    tmp.write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(hashes.items())))
    tmp.replace(out / "SHA256SUMS")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("smoke", "train", "evaluate", "all"), default="all")
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.jobs < 1:
        cli.error("--jobs must be positive")
    p.init_worker()
    smoke = args.mode == "smoke"
    out = setup(smoke, args.mode == "evaluate")
    seeds = (0,) if smoke else p.SEEDS
    if not (out / "frozen.json").exists():
        p.parallel(train_seed, [(out, seed, smoke) for seed in seeds], args.jobs)
    frozen = freeze(out, seeds, smoke)
    print("Frozen", len(seeds) * len(POLICIES), "flow models", frozen, flush=True)
    if args.mode == "train":
        return
    maps = p.test_layouts(smoke)
    p.parallel(evaluate_map, [(out, m, f, seeds, smoke, frozen) for m, f in maps], args.jobs)
    if freeze(out, seeds, smoke) != frozen:
        raise ValueError("Training artifacts changed during evaluation")
    merge(out, maps, frozen, smoke)
    label = "smoke validation" if smoke else "test"
    print(f"Saved {len(seeds)*len(POLICIES)*len(maps)*200:,} {label} episodes and forecasts in {out}")


if __name__ == "__main__":
    main()
