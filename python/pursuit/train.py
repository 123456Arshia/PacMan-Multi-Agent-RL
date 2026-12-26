"""Train the five fixed-budget graph policies. Never load validation labels here."""
import csv
import math
from time import perf_counter

import numpy as np
import torch

import _engine
from .data import RUN, layouts, read_samples
from .policy import Graph, network, objective

SEEDS = tuple(range(5))
EPOCHS = 8
BATCH = 512


def examples(graph, records):
    for start in range(0, len(records), BATCH):
        rows = records[start:start + BATCH]
        features, legal = graph.encode(rows["pos"].astype(np.int32))
        if not np.array_equal(legal, rows["regret"] != 255):
            raise ValueError("Layout disagrees with oracle action order")
        yield torch.from_numpy(features), torch.from_numpy(rows["regret"].copy())


def training_data():
    batches = []
    for maze, starts in layouts("train"):
        graph = Graph(*_engine.Layout(maze).graph())
        rows = read_samples(maze, starts, "train")
        batches.extend(examples(graph, rows))
    return tuple(torch.cat(tensors) for tensors in zip(*batches))


def checkpoint(seed):
    return RUN / f"graph_s{seed}.pt"


def fit_model(x, regret, seed, factory=network, epochs=EPOCHS):
    torch.manual_seed(seed)
    model = factory(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    log = []
    for epoch in range(epochs):
        phase = epoch / max(1, epochs - 1)
        lr = 0.0003 + 0.00135 * (1 + math.cos(math.pi * phase))
        opt.param_groups[0]["lr"] = lr
        start = perf_counter()
        total = 0.0
        for idx in torch.randperm(len(x)).split(BATCH):
            logits = model(x[idx]).squeeze(-1)
            loss = objective(logits, regret[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        if not math.isfinite(total):
            raise ArithmeticError("Non-finite training loss")
        log.append((seed, epoch+1, len(x), lr, total/len(x)))
        print(f"seed {seed} epoch {epoch+1} loss {total/len(x):.5f} ({perf_counter()-start:.1f}s)",
              flush=True)
    return model.eval(), log


def fit(x, regret, seed):
    model, log = fit_model(x, regret, seed)
    path = checkpoint(seed)
    torch.save(dict(seed=seed, epochs=EPOCHS, n_features=x.shape[-1], state=model.state_dict()),
               path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return log


def load(seed, directory=RUN):
    ckpt = torch.load(directory / checkpoint(seed).name, map_location="cpu", weights_only=True)
    if ckpt["seed"] != seed or ckpt["epochs"] != EPOCHS:
        raise ValueError("Wrong training run")
    model = network(ckpt["n_features"])
    model.load_state_dict(ckpt["state"])
    return model.eval()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x, regret = training_data()
    print("states, candidate actions, features:", tuple(x.shape), flush=True)
    with (RUN / "training.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "epoch", "states", "lr", "loss"])
        for seed in SEEDS:
            writer.writerows(fit(x, regret, seed))
            f.flush()
