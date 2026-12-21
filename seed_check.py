"""Post-selection diagnostic. These scores do not select or replace a model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from agents import network
from experiment import (ROOT, ENV, ALGORITHMS, TRAIN_SEED, SCREEN, TEST_SEEDS, make_env,
                        evaluate, train, load_actor, save)


def untrained(task, seed):
    env = make_env(task)
    torch.manual_seed(seed)
    actor = network(env.observation_space.shape[0], int(env.action_space.n), True)
    env.close()
    return evaluate(task, actor, TEST_SEEDS)[0]


def main():
    torch.set_num_threads(1)
    diagnostic = {"initial": {task: untrained(task, TRAIN_SEED) for task in ENV},
                  "cartpole": []}
    print("Before training", diagnostic["initial"], flush=True)
    for seed in (TRAIN_SEED, 7, 21, 123):
        row = dict(seed=seed, initial=untrained("cartpole", seed))
        for algo in ALGORITHMS:
            folder = ROOT / "results" / "cartpole" / algo
            result = json.loads((folder / "test.json").read_text())
            winner = folder / f"candidate-{result['chosen']}"
            fit = json.loads((winner / "validation.json").read_text())
            assert fit["best"]["step"] == SCREEN
            if seed == TRAIN_SEED:
                row[algo] = result["summary"]
                continue
            with TemporaryDirectory() as tmp:
                train("cartpole", algo, fit["gamma"], fit["lr"], SCREEN, Path(tmp), seed)
                actor = load_actor("cartpole", Path(tmp) / "actor.pt")
                row[algo] = evaluate("cartpole", actor, TEST_SEEDS)[0]
        diagnostic["cartpole"].append(row)
        print(seed, [row[k]["duration_mean"] for k in ("initial", *ALGORITHMS)], flush=True)
    save(ROOT / "results" / "seed_check.json", diagnostic)


if __name__ == "__main__":
    main()
