"""Post-hoc evaluation of frozen matched-control policies. No optimizer is used.

Use the fixed starts on the 24 training layouts, or apply the teacher's repeat
penalty to every long-budget policy on the 36 new layouts. Map-level checkpoints
make a replay resumable. All inputs are taken from the published archives.
"""
import argparse
import json
import platform
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.func import functional_call, vmap

import _fleet
import _engine
from controls_study import fleet, evaluate
from controls_study.learner import ARMS, network
from controls_study.run import BATCHES
from flow_study.run import ARCHIVE
from pursuit import phase2 as p
from pursuit.rl import legal_mask

import controls_report as report

ROOT = report.ROOT
DATA = report.DATA
DEFAULT = ROOT / "runs" / "review_replay"
FIVE_STEP = ("hybrid_n5", "qr_n5", "flow_n5")


class FrozenPanel:
    """Batch identical network architectures, with one lane per arm and seed."""

    def __init__(self, names, models, device, threads):
        self.names = names
        net = fleet.shell(models[0], device)
        self.weights = fleet.stack(models, device)
        self.act = vmap(lambda w, x: functional_call(net, w, (x,)).squeeze(-1))
        self.worlds = _fleet.Fleet(len(names), threads)
        self.host = fleet.Host(device)

    @torch.inference_mode()
    def play(self, world, starts, count, repeat, cells_per_map, cache_actions):
        n = len(self.names)
        for lane in range(n):
            self.worlds.assign(lane, world, starts, count, "P5")
        steps = np.zeros((n, count), np.uint8)
        won = np.zeros((n, count), bool)
        visits = fleet.Visits(list(range(n))) if repeat else None
        # The frozen greedy policies are time independent. Reuse a decision for
        # a position already scored by that same model on this map.
        cache = (np.full((n, cells_per_map**3), -1, np.int8)
                 if cache_actions and not repeat else None)
        for _ in range(100):
            counts, slots, cells = self.worlds.layout()
            lanes = np.repeat(np.arange(n), counts)
            if cache is not None:
                keys = (cells[:, 0] * cells_per_map + cells[:, 1]) * cells_per_map + cells[:, 2]
                moves = cache[lanes, keys].astype(np.int32)
                unknown = moves < 0
                if unknown.any():
                    x, _ = self.host.encode(self.worlds)
                    x = x[torch.from_numpy(unknown).to(x.device)]
                    needed = np.bincount(lanes[unknown], minlength=n)
                    scores = self.scores(x, needed)
                    moves[unknown] = scores.argmax(1).to(torch.int32).cpu().numpy()
                    cache[lanes[unknown], keys[unknown]] = moves[unknown]
            else:
                x, _ = self.host.encode(self.worlds)
                scores = self.scores(x, counts)
                if visits is not None:
                    values = scores.cpu().numpy().copy()
                    visits.adjust(values, lanes, slots, cells)
                    moves = values.argmax(1).astype(np.int32)
                    visits.record(moves)
                else:
                    moves = scores.argmax(1).to(torch.int32).cpu().numpy()
            steps[lanes, slots] += 1
            outcome = self.worlds.step(moves)
            won[lanes[outcome == 1], slots[outcome == 1]] = True
            if not self.worlds.rows:
                if (steps == 0).any() or ((steps != 100) & ~won).any():
                    raise ValueError("Incomplete episode")
                return steps, won
        raise RuntimeError("Episodes did not end at the horizon")

    def scores(self, x, counts):
        padded, index = fleet.pad(x, counts)
        scores = self.act(self.weights, padded).flatten(0, 1)[index]
        return scores.masked_fill(~legal_mask(x), -torch.inf)


def panels(device, threads, arms):
    report.verify()
    original = json.loads((DATA / "run.json").read_text())["source"]
    teachers, states = [], []
    for seed in p.SEEDS:
        teacher = ARCHIVE / "models" / f"gnn_il_s{seed}.pt"
        if p.digest(teacher) != original[str(teacher.relative_to(ROOT))]:
            raise ValueError(f"Changed teacher weights: {teacher}")
        teachers.append(p.read_model(ARCHIVE, seed, "gnn_il"))
        checkpoint = torch.load(DATA / "models" / f"seed{seed}.pt", map_location="cpu", weights_only=True)
        if checkpoint["seed"] != seed or set(checkpoint["states"]) != set(ARMS):
            raise ValueError(f"Invalid archive for seed {seed}")
        states.append(checkpoint["states"])
    result = [FrozenPanel([f"teacher/{s}" for s in p.SEEDS], teachers, device, threads)]
    for arm in arms:
        names, models = [], []
        for seed in p.SEEDS:
            model = network(arm)
            model.load_state_dict(states[seed][arm][BATCHES])
            names.append(f"{arm}/{seed}")
            models.append(model.eval())
        result.append(FrozenPanel(names, models, device, threads))
    return result


def inputs(split):
    if split == "train24":
        return p.data.layouts("train"), 200, False
    maps, count = evaluate.split("controls")
    return maps, count, True


def replay(split, device, threads, work, only, dest, arms, requested_count, cache_actions):
    layouts, available, repeat = inputs(split)
    count = requested_count or available
    if not 1 <= count <= available:
        raise ValueError(f"Expected 1 to {available} fixed starts per map")
    work.mkdir(parents=True, exist_ok=True)
    groups = panels(device, threads, arms)
    names = [name for group in groups for name in group.names]
    metadata = dict(split=split, starts_per_map=count, repeat_penalty=p.PENALTY if repeat else 0.,
                    device=str(device), machine=platform.machine(), torch=str(torch.__version__),
                    numpy=np.__version__, arms=list(arms), cache_actions=cache_actions and not repeat,
                    source_manifest=p.digest(DATA / "SHA256SUMS"),
                    teacher_manifest=p.digest(ARCHIVE / "SHA256SUMS"),
                    script_sha=p.digest(Path(__file__)))
    all_maps, all_steps, all_won = [], [], []
    began = monotonic()
    for i, (maze, start_file) in enumerate(layouts, 1):
        if only and only != maze.stem:
            continue
        filename = work / f"{maze.stem}.npz"
        record = dict(metadata, map=maze.stem, map_sha=p.digest(maze),
                      starts_sha=p.digest(start_file))
        if filename.exists():
            with np.load(filename) as saved:
                if json.loads(str(saved["meta"])) != record or saved["names"].tolist() != names:
                    raise ValueError(f"Replay inputs changed: {filename}")
                steps, won = saved["steps"], saved["captured"]
        else:
            elapsed = monotonic()
            world = _fleet.World(maze)
            starts = world.starts(start_file)
            cells_per_map = len(_engine.Layout(maze).graph()[0])
            parts = [group.play(world, starts, count, repeat, cells_per_map, cache_actions)
                     for group in groups]
            steps, won = map(np.concatenate, zip(*parts))
            tmp = filename.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, names=names, steps=steps, captured=won, meta=json.dumps(record))
            tmp.replace(filename)
            print(f"{i}/{len(layouts)} {maze.stem}: {won.mean():.1%} mean in {monotonic()-elapsed:.1f}s", flush=True)
        all_maps.append(maze.stem)
        all_steps.append(steps)
        all_won.append(won)
    if only:
        return
    if len(all_maps) != len(layouts):
        raise ValueError("Incomplete replay")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, maps=all_maps, names=names, steps=np.stack(all_steps),
                        captured=np.stack(all_won), meta=json.dumps(metadata))
    tmp.replace(dest)
    print(f"Saved {sum(x.size for x in all_won):,} episodes to {dest} in {monotonic()-began:.1f}s.", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=("train24", "repeat36"), required=True)
    cli.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    cli.add_argument("--threads", type=int, default=4)
    cli.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(FIVE_STEP))
    cli.add_argument("--count", type=int, help="Number of fixed starts per map (default: all available)")
    cli.add_argument("--no-cache", action="store_true", help="Re-score greedy states on every visit")
    cli.add_argument("--only", help="Run a single test map, without merging the replay")
    cli.add_argument("--output", type=Path, help="Merged replay file (default: under runs/)")
    args = cli.parse_args()
    if args.threads < 1:
        cli.error("threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = fleet.pick(args.device)
    _, available, _ = inputs(args.split)
    arm_id = "-".join(args.arms)
    work = DEFAULT / f"{args.split}-{device.type}-{args.count or available}-{arm_id}{'-uncached' if args.no_cache else ''}"
    replay(args.split, device, args.threads, work, args.only,
           args.output or work / "episodes.npz", args.arms, args.count, not args.no_cache)


if __name__ == "__main__":
    main()
