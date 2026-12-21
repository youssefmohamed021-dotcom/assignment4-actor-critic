"""Export only W&B panel definitions and tables, then plot verified W&B histories."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
TASKS = {"cartpole": "CartPole-v1", "acrobot": "Acrobot-v1", "mountaincar": "MountainCar-v0"}
COLORS = {"ppo": "#116A8B", "sac": "#BC541F", "a2c": "#227A52"}
INK = "#162E42"


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def export_panels(cloud, dest):
    # Never export the full W&B config, which includes machine metadata.
    files = next((ROOT / "wandb").glob("run-*-" + cloud["id"] + "/files"))
    conf = yaml.safe_load((files / "config.yaml").read_text(encoding="utf-8"))
    summary = read(files / "wandb-summary.json")
    tables = {k: read(files / summary[k]["path"]) for k in
              ("duration_curve_table", "validation_curve_table", "screening")}
    data = {"url": cloud["url"], "panels": conf["_wandb"]["value"]["visualize"], "tables": tables}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def plot(task, native):
    charts = ROOT / "charts"
    fig, axes = plt.subplots(3, 3, figsize=(15, 9), gridspec_kw={"width_ratios": [1.1, 1.2, .9]})
    fig.subplots_adjust(left=.092, right=.975, top=.805, bottom=.125, hspace=.53, wspace=.29)
    fig.text(.033, .935, TASKS[task], fontsize=23, weight="bold", color=INK)
    fig.text(.033, .895, "W&B experiment histories    /    100 greedy tests per policy    /    "
             + ("Longer balance is better" if task == "cartpole" else "Fewer steps to the goal are better"),
             fontsize=12, color="#526477")
    for j, title in enumerate(["Validation return", "Test duration in steps", "Screening return"]):
        fig.text(axes[0, j].get_position().x0, .845, title, fontsize=14, color=INK, weight="bold")
    limits = {"cartpole": ((0, 520), (0, 525)), "acrobot": ((-520, -40), (45, 310)),
              "mountaincar": ((-205, -95), (75, 185))}
    for row, (algo, color) in enumerate(COLORS.items()):
        folder = ROOT / "results" / task / algo
        cloud, result = read(folder / "cloud.json"), read(folder / "test.json")
        source = charts / "wandb" / f"{task}-{algo}.json"
        if native:
            export_panels(cloud, source)
        tables = read(source)["tables"]
        raw = cloud["validation"]
        steps = np.array([d["transitions"] for d in raw])
        x = np.array([d["episode"] for d in cloud["test"]])
        y = np.array([d["test/duration"] for d in cloud["test"]])
        assert tables["duration_curve_table"]["data"] == [
            [d["episode"], d["test/duration"], d["test/seed"]] for d in cloud["test"]]
        assert list(y) == [d["duration"] for d in result["episodes"]]
        assert tables["validation_curve_table"]["data"] == [
            [d["transitions"], k, d[f"candidate{j}/return"]]
            for j, k in enumerate(("Screen winner", "Long horizon")) for d in raw]
        va, test, grid = axes[row]
        fig.text(.03, va.get_position().y1-.022, algo.upper(), color=color, weight="bold", fontsize=13)
        for ax, lim in zip((va, test), limits[task]):
            ax.set_ylim(*lim)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#DAE2EA", lw=.8)
            ax.tick_params(length=0, pad=5, colors="#486072", labelsize=9)
            ax.set_axisbelow(True)
        for j in (0, 1):
            va.plot(steps/1000, [d[f"candidate{j}/return"] for d in raw], color=color,
                    lw=2, marker=["o", "s"][j], markersize=4, ls=["-", "--"][j])
        choice = result["chosen"]
        best = read(folder / f"candidate-{choice}" / "validation.json")["best"]
        va.scatter([best["step"]/1000], [best["reward_mean"]], s=110, marker="o",
                   facecolors="none", edgecolors=INK, zorder=5, clip_on=False)
        va.set_xticks([8.192, 24.576, 40.96, 57.344, 65.536], ["8.2k", "24.6k", "41k", "57.3k", "65.5k"])
        test.plot(x, y, color=color, lw=.8, alpha=.48)
        test.scatter(x, y, s=9, color=color)
        test.set_xlim(-1, 102)
        test.set_xticks([1, 20, 40, 60, 80, 100])
        vals = np.array([r[2] for r in tables["screening"]["data"]]).reshape(3, 3)
        grid.imshow(vals, cmap="Blues", aspect="auto", vmin=limits[task][0][0], vmax=limits[task][0][1])
        grid.set_xticks([0,1,2], ["0.001", "0.0001", "0.00001"])
        grid.set_yticks([0,1,2], ["0.5", "0.7", "0.9"])
        grid.spines[:].set_visible(False)
        grid.tick_params(length=0, pad=6, colors="#486072", labelsize=9)
        for (i, j), v in np.ndenumerate(vals):
            grid.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=10,
                      color="white" if v > np.mean(limits[task][0]) else INK)
    for ax, label in zip(axes[-1], ("Training transitions", "Test episode", "Learning rate   /   rows show γ")):
        ax.set_xlabel(label, color=INK, labelpad=8, fontsize=10)
    fig.text(.033, .021, "Solid circles show the grid winner. Dashed squares show γ = 0.99, LR = 0.001. "
             "The ring marks the selected checkpoint. Higher return is better.", fontsize=10, color=INK)
    fig.savefig(charts / f"{task}.png", dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-native", action="store_true",
                        help="Export panel definitions and tables from local W&B logs")
    args = parser.parse_args()
    for task in TASKS:
        plot(task, args.export_native)
