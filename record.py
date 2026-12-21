"""Record one independent, deterministic rollout per selected policy."""
import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
import gymnasium as gym
import imageio_ffmpeg
import numpy as np
import torch

from experiment import ROOT, ENV, ALGORITHMS, features, load_actor, save


def check_movie(path, steps):
    stream = imageio_ffmpeg.read_frames(str(path))
    try:
        meta = next(stream)
        frames = sum(1 for _ in stream)
    finally:
        stream.close()
    if frames != steps + 1:
        raise ValueError(f"{path} has {frames} frames for {steps} steps")
    return dict(frames=frames, fps=meta["fps"], size=meta["size"])


@torch.no_grad()
def record(folder, output, seed=2026):
    result = json.loads((folder / "test.json").read_text())
    task = result["task"]
    name = task + "-" + result["algorithm"]
    actor = load_actor(task, folder / f"candidate-{result['chosen']}" / "actor.pt")
    output.mkdir(parents=True, exist_ok=True)
    dst = output / (name + ".mp4")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        env = gym.wrappers.RecordVideo(
            gym.make(ENV[task], render_mode="rgb_array"), str(Path(tmp) / "frames"),
            name_prefix=name, episode_trigger=lambda episode: episode == 0, disable_logger=True)
        try:
            x, _ = env.reset(seed=seed)
            steps, total = 0, 0.0
            while True:
                obs = torch.from_numpy(features(task, np.stack([x])))
                x, r, terminated, truncated, _ = env.step(int(actor(obs).argmax(-1).item()))
                steps += 1
                total += float(r)
                if terminated or truncated:
                    break
        finally:
            env.close()
        mp4, = (Path(tmp) / "frames").glob("*.mp4")
        info = check_movie(mp4, steps)
        mp4.replace(dst)
    info.update(seed=seed, duration=steps, reward=total, terminated=bool(terminated),
                truncated=bool(truncated), chosen=result["chosen"])
    save(dst.with_suffix(".json"), info)
    print(name, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "videos")
    parser.add_argument("--available", action="store_true", help="Only record completed, missing videos")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for task in ENV:
        for algo in ALGORITHMS:
            folder = args.results / task / algo
            if args.available and (not (folder / "test.json").exists()
                    or (args.out / f"{task}-{algo}.json").exists()):
                continue
            record(folder, args.out)
