"""Log measured results to W&B and verify all test and validation points on readback."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import wandb

from experiment import ALGORITHMS, ENV, GRID, ROOT, save

PROJECT = "assignment4-actor-critic"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def history(folder):
    result = read(folder / "test.json")
    screening = [read(folder / f"screen-{g}-{lr}.json") for g, lr in GRID]
    finalists = [read(folder / f"candidate-{i}" / "validation.json") for i in (0, 1)]
    selected = finalists[result["chosen"]]
    cfg = dict(environment=result["environment"], algorithm=result["algorithm"],
               train_seed=result["seed"], gamma=selected["gamma"], learning_rate=selected["lr"],
               train_steps=selected["steps"], checkpoint=selected["best"]["step"],
               selected_candidate=result["chosen"], validation_episodes=8,
               test_episodes=len(result["episodes"]), strategy="greedy", lanes=16,
               reward="raw" if result["task"] == "cartpole" else "dense train, raw evaluation")
    grid = [[tr["gamma"], tr["lr"], tr["best"]["reward_mean"],
             tr["best"]["duration_std"], tr["train_seconds"]] for tr in screening]
    validation = []
    for i, check in enumerate(selected["checks"]):
        d = {"transitions": check["step"], "valid/return": check["reward_mean"],
             "valid/duration": check["duration_mean"], "valid/successes": check["successes"]}
        for key in ("entropy", "critic_loss", "policy_loss", "train_seconds"):
            d["train/" + key] = check[key]
        for j, candidate in enumerate(finalists):
            d[f"candidate{j}/return"] = candidate["checks"][i]["reward_mean"]
        validation.append(d)
    test = [{"episode": i, "test/duration": ep["duration"], "test/return": ep["reward"],
             "test/success": int(ep["success"]), "test/seed": ep["seed"]}
            for i, ep in enumerate(result["episodes"], 1)]
    summary = {"final/" + k: v for k, v in result["summary"].items()}
    summary.update({"final/fit_seconds": selected["train_seconds"],
                    "final/checkpoint_seconds": selected["best"]["train_seconds"],
                    "final/search_seconds": sum(t["train_seconds"] for t in screening + finalists)})
    return cfg, grid, validation, test, summary


def upload(data, entity, project, name, rid):
    cfg, grid, validation, test, summary = data
    with wandb.init(entity=entity, project=project, name=name, id=rid, resume="allow",
                    config=cfg, group=cfg["environment"], job_type="evaluation", mode="online",
                    settings=wandb.Settings(disable_git=True, save_code=False, silent=True)) as run:
        run.define_metric("transitions")
        run.define_metric("episode")
        for section in ("valid", "train", "candidate0", "candidate1"):
            run.define_metric(section + "/*", step_metric="transitions")
        run.define_metric("test/*", step_metric="episode")
        for step, row in enumerate(validation + test):
            if step >= run.step:
                run.log(row, step=step)
        if run.step <= len(validation) + len(test):
            table = wandb.Table(columns=["episode", "duration", "seed"],
                                data=[[d["episode"], d["test/duration"], d["test/seed"]] for d in test])
            run.log({
                "screening": wandb.Table(columns=["gamma", "lr", "mean_return", "duration_sd",
                                                  "seconds"], data=grid),
                "duration_curve": wandb.plot.line(table, "episode", "duration",
                                                  title=f"{name} | Test episode duration (steps)"),
                "validation_curve": wandb.plot.line_series(
                    xs=[d["transitions"] for d in validation],
                    ys=[[d[f"candidate{j}/return"] for d in validation] for j in range(2)],
                    keys=["Screen winner", "Long horizon"], title=f"{name} | Validation return",
                    xname="transitions")})
        run.summary.update(summary)
        print("Logged", name, run.url, flush=True)


def verify(entity, project, rid, data):
    cfg, grid, validation, test, summary = data
    api = wandb.Api(timeout=45)
    remote = api.run(f"{entity}/{project}/{rid}")
    if remote.state != "finished":
        raise ValueError(f"Run {rid} state is {remote.state}")
    for key in ("algorithm", "environment", "checkpoint"):
        if remote.config[key] != cfg[key]:
            raise ValueError(key)
    for key, value in summary.items():
        if abs(remote.summary[key] - value) > 1e-4:
            raise ValueError(key)
    rows = list(remote.scan_history(page_size=200))
    out = {}
    for name, group, keys in [
            ("validation", validation, ("transitions", "candidate0/return", "candidate1/return")),
            ("test", test, ("episode", "test/seed", "test/duration", "test/return", "test/success"))]:
        points = [{k: r[k] for k in keys} for r in rows if keys[1] in r and r[keys[1]] is not None]
        if points != [{k: r[k] for k in keys} for r in group]:
            raise ValueError(f"{name} history mismatch, read {len(points)} rows")
        out[name] = points
    for key in ("screening", "duration_curve_table", "validation_curve_table"):
        if key not in remote.summary:
            raise ValueError(f"W&B table {key} missing, found {list(remote.summary.keys())}")
    return dict(id=rid, url=remote.url, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entity", required=True, help="Your W&B username or team")
    ap.add_argument("--project", default=PROJECT)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--available", action="store_true", help="Skip unfinished local experiments")
    ap.add_argument("--verify", action="store_true", help="Read back existing runs without uploading")
    args = ap.parse_args()
    pending = []
    known = set()
    if not args.verify:
        api = wandb.Api(timeout=45)
        if any(p.name == args.project for p in api.projects(entity=args.entity)):
            known = {r.id for r in api.runs(f"{args.entity}/{args.project}")
                     if r.state == "finished"}
    for task in ENV:
        for algo in ALGORITHMS:
            folder = args.results / task / algo
            if args.available and not (folder / "test.json").exists():
                continue
            data = history(folder)
            name = f"{task}-{algo}"
            checksum = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
            rid = name + "-" + checksum[:12]
            path = folder / "cloud.json"
            if path.exists():
                existing = read(path)
                if (existing["id"], existing["entity"], existing["project"]) == (
                        rid, args.entity, args.project) and not args.verify:
                    print("Verified previously", name)
                    continue
            if not args.verify and rid not in known:
                upload(data, args.entity, args.project, name, rid)
            pending.append((name, rid, data, path))
    # New summaries and histories may take time to appear in the public API.
    for name, rid, data, path in pending:
        for attempt in range(7):
            try:
                info = verify(args.entity, args.project, rid, data)
                break
            except Exception as error:
                if attempt == 6:
                    raise
                print("Retrying", name, type(error).__name__, str(error)[:200], flush=True)
                time.sleep(5 * (attempt + 1))
        save(path, dict(entity=args.entity, project=args.project, **info))
        print("Verified", name, len(info["test"]), "test episodes", flush=True)


if __name__ == "__main__":
    main()
