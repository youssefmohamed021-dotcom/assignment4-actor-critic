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


class OrderedRecordVideo(gym.wrappers.RecordVideo):
    """Use Gymnasium's capture logic but encode by frame index, not by timestamp."""

    def stop_recording(self):
        # Timestamp rounding can duplicate earlier frames even at the correct
        # frame count. Send each RGB frame exactly once, including termination.
        frames = self.recorded_frames
        path = Path(self.video_folder) / f"{self._video_name}.mp4"
        self.recorded_frames = []
        self.recording = False
        self._video_name = None
        if not frames:
            return
        height, width = frames[0].shape[:2]
        writer = imageio_ffmpeg.write_frames(
            str(path), (width, height), fps=self.frames_per_sec, quality=9,
            macro_block_size=1, output_params=["-movflags", "+faststart"])
        try:
            writer.send(None)
            for frame in frames:
                writer.send(np.ascontiguousarray(frame))
        finally:
            writer.close()
        self.movie_info = check_movie(path, len(frames) - 1, frames)


def check_movie(path, steps, reference=None):
    stream = imageio_ffmpeg.read_frames(str(path))
    try:
        meta = next(stream)
        if reference is None:
            frames = sum(1 for _ in stream)
        else:
            frames = 0
            for raw, expected in zip(stream, reference, strict=True):
                decoded = np.frombuffer(raw, dtype=np.uint8).reshape(expected.shape)
                # Allow small codec errors. Compare spatial samples to avoid
                # allocating multiple full-sized arrays for each frame.
                delta = decoded[::3, ::3].astype(np.int16) - expected[::3, ::3]
                if np.abs(delta).mean() > 0.5:
                    raise ValueError(f"{path} diverges from the replay at step {frames}")
                frames += 1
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
        env = OrderedRecordVideo(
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
        info = env.movie_info
        if info["frames"] != steps + 1:
            raise ValueError(f"Missing reset or step frame for {name}")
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
