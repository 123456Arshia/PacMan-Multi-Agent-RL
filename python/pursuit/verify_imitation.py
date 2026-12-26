"""Re-train imitation in isolation and compare all parameter tensors to the frozen teachers."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import train
from .evaluate import frozen_models


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights = frozen_models()
    x, regret = train.training_data()
    with TemporaryDirectory(dir=train.RUN) as tmp, patch.object(train, "RUN", Path(tmp)):
        for seed in train.SEEDS:
            train.fit(x, regret, seed)
            replay = train.load(seed, Path(tmp)).state_dict()
            expected = train.load(seed, weights).state_dict()
            torch.testing.assert_close(replay, expected, rtol=0, atol=0)
            print(f"Seed {seed}: all tensors identical", flush=True)


if __name__ == "__main__":
    main()
