"""Fast algorithm checks and a full replay of the shipped results."""
import json
import math
import unittest

import gymnasium as gym
import numpy as np
import torch

from agents import DiscreteSAC, OnPolicy, Replay, gae, soft_value
from experiment import (ALGORITHMS, BUDGET, ENV, GRID, ROOT, SCREEN, TEST_SEEDS, VALID_SEEDS,
                        evaluate, features, load_actor, rank, summarize)
from record import check_movie

torch.set_num_threads(1)


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Algorithms(unittest.TestCase):
    def test_gae_resets_and_bootstraps(self):
        # The second transition times out, the third truly terminates.
        r = torch.tensor([[1.], [2.], [100.]])
        val = torch.tensor([[1.], [2.], [3.]])
        nxt = torch.tensor([[2.], [4.], [999.]])
        term = torch.tensor([[False], [False], [True]])
        done = torch.tensor([[False], [True], [True]])
        adv, ret = gae(r, val, nxt, term, done, gamma=0.5, lam=1.)
        torch.testing.assert_close(adv, torch.tensor([[2.], [2.], [97.]]))
        torch.testing.assert_close(ret, torch.tensor([[3.], [4.], [100.]]))

    def test_soft_value(self):
        logp = torch.tensor([[.5, .5]]).log()
        value = soft_value(logp, torch.tensor([[1., 5.]]), .1)
        self.assertAlmostEqual(float(value), 3 + .1 * math.log(2), places=6)

    def test_replay_wrap(self):
        memory = Replay(1, capacity=4)
        for start in (0, 2, 4):
            x = torch.arange(start, start+2).float()
            memory.add((x[:, None], x.long(), x, x[:, None]+1, x > 3))
        self.assertEqual(sorted(memory.data[2].tolist()), [2., 3., 4., 5.])
        s, a, r, nxt, term = memory.sample(100)
        torch.testing.assert_close(s.flatten(), r)
        torch.testing.assert_close(r.long(), a)
        torch.testing.assert_close(nxt.flatten(), r+1)
        self.assertTrue((term == (r > 3)).all())

    def test_optimizers_and_targets(self):
        for algo, length in (("ppo", 32), ("a2c", 8), ("sac", 64)):
            with self.subTest(algo=algo):
                torch.manual_seed(42)
                agent = (DiscreteSAC(4, 2, .001, .9) if algo == "sac"
                         else OnPolicy(algo, 4, 2, .001, .9))
                before = agent.actor[4].weight.detach().clone()
                if algo == "sac":
                    target = agent.target[0][4].weight.clone()
                for _ in range(length):
                    done = torch.rand(16) < .1
                    loss = agent.observe((torch.randn(16, 4), torch.randint(2, (16,)),
                                          torch.randn(16), torch.randn(16, 4), done, done))
                self.assertTrue(all(map(math.isfinite, loss)))
                self.assertFalse(torch.equal(before, agent.actor[4].weight))
                if algo == "sac":
                    self.assertFalse(any(p.requires_grad for p in agent.target.parameters()))
                    torch.testing.assert_close(agent.target[0][4].weight,
                                               target.lerp(agent.q[0][4].weight, agent.tau))


def replay_frames(task, actor, seed):
    """Independently render the initial observation and all post-action states."""
    env = gym.make(ENV[task], render_mode="rgb_array")
    try:
        state, _ = env.reset(seed=seed)
        yield env.render()
        while True:
            with torch.no_grad():
                obs = torch.from_numpy(features(task, state[None, :]))
                action = actor(obs).argmax(-1).item()
            state, _, terminated, truncated, _ = env.step(action)
            yield env.render()
            if terminated or truncated:
                break
    finally:
        env.close()


class Evidence(unittest.TestCase):
    def test_all_results(self):
        for task in ENV:
            for algo in ALGORITHMS:
                with self.subTest(task=task, algo=algo):
                    folder = ROOT / "results" / task / algo
                    trials = [get(folder / f"screen-{g}-{lr}.json") for g, lr in GRID]
                    self.assertEqual([(t["gamma"], t["lr"]) for t in trials], GRID)
                    self.assertTrue(all(t["steps"] == SCREEN for t in trials))
                    winner = max(trials, key=lambda t: rank(t["best"]))
                    candidates = [get(folder / f"candidate-{i}" / "validation.json") for i in (0, 1)]
                    self.assertEqual((winner["gamma"], winner["lr"]),
                                     (candidates[0]["gamma"], candidates[0]["lr"]))
                    self.assertEqual((candidates[1]["gamma"], candidates[1]["lr"]), (.99, .001))
                    for i, trial in enumerate(candidates):
                        self.assertEqual(trial["steps"], BUDGET)
                        self.assertEqual([s["step"] for s in trial["checks"]],
                                         list(range(SCREEN, BUDGET + 1, SCREEN)))
                        self.assertEqual(trial["best"], max(trial["checks"], key=rank))
                        model = load_actor(task, folder / f"candidate-{i}" / "actor.pt")
                        stats, _ = evaluate(task, model, VALID_SEEDS)
                        for key, value in stats.items():
                            self.assertEqual(trial["best"][key], value)
                    choice = max(range(2), key=lambda i: rank(candidates[i]["best"]))
                    result = get(folder / "test.json")
                    self.assertEqual(choice, result["chosen"])
                    model = load_actor(task, folder / f"candidate-{choice}" / "actor.pt")
                    stats, rows = evaluate(task, model, TEST_SEEDS)
                    self.assertEqual(rows, result["episodes"])
                    self.assertEqual(stats, result["summary"])
                    self.assertEqual(stats, summarize(rows))
                    self.assertEqual(len(rows), 100)
                    self.assertFalse(set(TEST_SEEDS).intersection(VALID_SEEDS))
                    for row in rows:
                        steps = row["duration"]
                        reward = steps if task == "cartpole" else -steps
                        if task == "acrobot" and row["terminated"]:
                            reward += 1
                        self.assertEqual(row["reward"], reward)
                    print("Replayed", task, algo, "100 tests")

    def test_movies(self):
        for task in ENV:
            for algo in ALGORITHMS:
                with self.subTest(task=task, algo=algo):
                    path = ROOT / "videos" / f"{task}-{algo}.mp4"
                    meta = get(path.with_suffix(".json"))
                    self.assertNotIn(meta["seed"], TEST_SEEDS)
                    choice = get(ROOT / "results" / task / algo / "test.json")["chosen"]
                    self.assertEqual(choice, meta["chosen"])
                    actor = load_actor(task, ROOT / "results" / task / algo /
                                       f"candidate-{choice}" / "actor.pt")
                    _, (episode,) = evaluate(task, actor, [meta["seed"]])
                    for field in ("duration", "reward", "terminated", "truncated"):
                        self.assertEqual(meta[field], episode[field])
                    original = replay_frames(task, actor, meta["seed"])
                    info = check_movie(path, meta["duration"], original)
                    self.assertEqual(info["frames"], meta["frames"])
                    self.assertEqual(info["fps"], meta["fps"])
                    self.assertEqual(list(info["size"]), meta["size"])


if __name__ == "__main__":
    unittest.main()
