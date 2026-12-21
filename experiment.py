"""Gymnasium training, validation, checkpoint selection and held-out evaluation."""
import argparse
import itertools
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from agents import DiscreteSAC, OnPolicy, network

ROOT = Path(__file__).resolve().parent
ENV = {"cartpole": "CartPole-v1", "acrobot": "Acrobot-v1", "mountaincar": "MountainCar-v0"}
ALGORITHMS = ("ppo", "sac", "a2c")
GRID = list(itertools.product((0.5, 0.7, 0.9), (0.001, 0.0001, 0.00001)))
LANES = 16
TRAIN_SEED = 42
VALID_SEEDS = range(20000, 20008)
TEST_SEEDS = range(10000, 10100)
SCREEN, BUDGET = 8192, 65536


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def features(task, x):
    """Fixed, identical state scaling for all policies within an environment."""
    if task == "cartpole":
        return x * np.array([1, 1, 5, 1], np.float32)
    if task == "acrobot":
        return x * np.array([1, 1, 1, 1, 0.4, 0.2], np.float32)
    return (x + np.array([0.5, 0], np.float32)) * np.array([1, 35], np.float32)


def potential(task, x):
    if task == "acrobot":
        c1, s1, c2, s2 = x[:, :4].T
        return 2 * (-c1 - c1 * c2 + s1 * s2)
    pos, vel = x.T
    return 30000 * (0.5 * vel ** 2 + 0.0025 / 3 * np.sin(3 * pos))


def training_reward(task, x, nxt, reward, term):
    # Dense feedback for swing-up. Evaluation always uses the original reward.
    if task == "cartpole":
        return reward
    return 0.05 * reward + potential(task, nxt) - potential(task, x) + 5.0 * term


def make_env(task):
    return gym.make(ENV[task], disable_env_checker=True)


@torch.no_grad()
def evaluate(task, actor, seeds):
    """Batch only inference. Each episode uses its own unmodified Gymnasium env."""
    envs = [make_env(task) for _ in seeds]
    try:
        states = [e.reset(seed=s)[0] for e, s in zip(envs, seeds)]
        records = [dict(seed=s, duration=0, reward=0.0) for s in seeds]
        active = list(range(len(envs)))
        while active:
            obs = features(task, np.stack([states[i] for i in active]))
            acts = actor(torch.from_numpy(obs)).argmax(-1).tolist()
            keep = []
            for i, act in zip(active, acts):
                states[i], r, term, trunc, _ = envs[i].step(act)
                row = records[i]
                row["reward"] += float(r)
                row["duration"] += 1
                if term or trunc:
                    row.update(terminated=bool(term), truncated=bool(trunc))
                    row["success"] = row["duration"] == 500 if task == "cartpole" else bool(term)
                else:
                    keep.append(i)
            active = keep
    finally:
        for e in envs:
            e.close()
    return summarize(records), records


def summarize(records):
    stats = {"successes": sum(int(t["success"]) for t in records), "episodes": len(records)}
    for field in ("duration", "reward"):
        values = [t[field] for t in records]
        stats[field + "_mean"] = float(np.mean(values))
        stats[field + "_std"] = float(np.std(values))
        stats[field + "_min"] = min(values)
        stats[field + "_max"] = max(values)
    return stats


def rank(row):
    return row["reward_mean"], -row["duration_std"]


def train(task, algo, gamma, lr, steps, directory, seed=TRAIN_SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    start = time.perf_counter()
    envs = [make_env(task) for _ in range(LANES)]
    x = np.stack([env.reset(seed=seed + i)[0] for i, env in enumerate(envs)])
    dim, na = x.shape[1], int(envs[0].action_space.n)
    agent = (DiscreteSAC(dim, na, lr, gamma) if algo == "sac"
             else OnPolicy(algo, dim, na, lr, gamma))
    checks, losses = [], []
    elapsed = 0.0
    best = None
    for step in range(LANES, steps + 1, LANES):
        obs = torch.from_numpy(features(task, x))
        with torch.no_grad():
            probs = agent.actor(obs).softmax(-1)
            actions = torch.multinomial(probs, 1).flatten()
        results = [e.step(a) for e, a in zip(envs, actions.tolist())]
        nxt, rewards, term, trunc, _ = zip(*results)
        nxt = np.stack(nxt)
        term, ends = np.array(term), np.logical_or(term, trunc)
        r = training_reward(task, x, nxt, np.array(rewards), term)
        loss = agent.observe((obs, actions, torch.as_tensor(r, dtype=torch.float32),
                              torch.from_numpy(features(task, nxt)), torch.from_numpy(term),
                              torch.from_numpy(ends)))
        if loss is not None:
            losses.append(loss)
        x = nxt
        for i in np.flatnonzero(ends):
            x[i] = envs[i].reset()[0]
        if step % SCREEN == 0:
            elapsed += time.perf_counter() - start
            stats, _ = evaluate(task, agent.actor, VALID_SEEDS)
            stats.update(step=step, train_seconds=elapsed)
            stats.update(zip(("policy_loss", "critic_loss", "entropy"), np.mean(losses, axis=0).tolist()))
            losses.clear()
            checks.append(stats)
            if best is None or rank(stats) > rank(best):
                best = stats
                if directory:
                    torch.save(agent.actor.state_dict(), directory / "actor.pt")
            start = time.perf_counter()
    for e in envs:
        e.close()
    return dict(gamma=gamma, lr=lr, steps=steps, train_seconds=elapsed, best=best, checks=checks)


def load_actor(task, path):
    e = make_env(task)
    net = network(e.observation_space.shape[0], int(e.action_space.n), True)
    e.close()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def study(task, algo, root):
    dest = root / task / algo
    dest.mkdir(parents=True, exist_ok=True)
    trials = []
    print("Starting", task, algo, flush=True)
    for gamma, lr in GRID:
        path = dest / f"screen-{gamma}-{lr}.json"
        if not path.exists():
            save(path, train(task, algo, gamma, lr, SCREEN, None))
        tr = json.loads(path.read_text())
        trials.append(tr)
        print(task, algo, gamma, lr, round(tr["best"]["reward_mean"], 2),
              round(tr["train_seconds"], 2), flush=True)
    winner = max(trials, key=lambda tr: rank(tr["best"]))
    # Also test a longer planning horizon with a common reference learning rate.
    pairs = [(winner["gamma"], winner["lr"]), (0.99, 0.001)]
    finalists = []
    for j, (gamma, lr) in enumerate(pairs):
        folder = dest / f"candidate-{j}"
        folder.mkdir(exist_ok=True)
        path = folder / "validation.json"
        if not path.exists() or not (folder / "actor.pt").exists():
            save(path, train(task, algo, gamma, lr, BUDGET, folder))
        tr = json.loads(path.read_text())
        finalists.append(tr)
        print(task, algo, "candidate", j, tr["best"], flush=True)
    chosen = max(range(2), key=lambda j: rank(finalists[j]["best"]))
    actor = load_actor(task, dest / f"candidate-{chosen}" / "actor.pt")
    stats, episodes = evaluate(task, actor, TEST_SEEDS)
    save(dest / "test.json", dict(task=task, environment=ENV[task], algorithm=algo,
         seed=TRAIN_SEED, chosen=chosen, summary=stats, episodes=episodes))
    print("FINAL", task, algo, stats, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=[*ENV, "all"], default="all")
    parser.add_argument("--algo", choices=[*ALGORITHMS, "all"], default="all")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for task in (ENV if args.env == "all" else [args.env]):
        for algo in (ALGORITHMS if args.algo == "all" else [args.algo]):
            study(task, algo, args.out)


if __name__ == "__main__":
    main()
