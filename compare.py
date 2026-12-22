"""Supplement 03. Run fixed-weight EWC on the archived task streams."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

from run import PROTOCOL, paired, write_csv, write_json
import numpy as np
from sklearn.datasets import load_digits

from theo_cl.digits import make_tasks, score_path
from theo_cl.ewc import fit_path

ROOT = PROTOCOL.parent.parent
STRENGTHS = {"current": 0., "ewc": 1.}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run_group(group, X, labels, out):
    archive = ROOT / "results" / group
    config = json.loads(PROTOCOL.read_text())
    saved = json.loads((archive / "run.json").read_text())
    if saved["group"] != group or saved["protocol"] != config:
        raise ValueError("archive and active protocol differ")
    spec = config["groups"][group]
    seeds = range(spec["start"], spec["start"] + spec["count"])
    original = read_csv(archive / "seeds.csv")
    examples = {(int(r["seed"]), int(r["task"])): r
                for r in read_csv(archive / "trajectory.csv")
                if r["method"] == "top" and r["task"] == r["after"]}
    rows, records = [], []
    for seed in seeds:
        tasks = make_tasks(X, labels, seed, **config["data"])
        for i, task in enumerate(tasks, 1):
            ref = examples[seed, i]
            if (task.negative, task.positive) != (int(ref["negative"]), int(ref["positive"])):
                raise ValueError("task pairing differs from the reference")
        for method, strength in STRENGTHS.items():
            start = perf_counter()
            path = fit_path(((task.F, task.target) for task in tasks),
                            ridge=config["data"]["ridge"], strength=strength)
            elapsed = perf_counter() - start
            metrics, history = score_path(tasks, path)
            first = examples[seed, 1]
            for k in ("accuracy_pct", "train_loss"):
                if not abs(history[0][k] - float(first[k])) <= 1e-10:
                    raise ArithmeticError(f"first task mismatch on {k}")
            exceeded = []
            for r in history:
                limit = (r["after"] - 1) * config["policy"]["budget"]
                if r["task"] == r["after"]:
                    exceeded.append(r["old_delta_sum"] > limit + 1e-8)
                records.append(dict(seed=seed, method=method, **r, reference_limit=limit))
            rows.append(dict(seed=seed, method=method, **metrics, train_seconds=elapsed,
                             over_final=int(exceeded[-1]), over_any=int(any(exceeded))))

    # Pair by seed. Archived results are never an input to fit_path.
    methods = [*STRENGTHS, "top", "choose"]
    by_method = {}
    for m in methods:
        entries = [r for r in rows + original if r["method"] == m]
        lookup = {int(r["seed"]): r for r in entries}
        if len(entries) != len(seeds) or set(lookup) != set(seeds):
            raise ValueError(f"{m} does not cover the planned seeds exactly once")
        by_method[m] = {k: [float(lookup[s][k]) for s in seeds] for k in metrics}
    means = {m: {k: float(np.mean(v)) for k, v in table.items()}
             for m, table in by_method.items()}
    differences = {m: {k: paired(by_method["ewc"][k], table[k]) for k in metrics}
                   for m, table in by_method.items() if m != "ewc"}
    counts = {m: {k: sum(r[k] for r in rows if r["method"] == m)
                  for k in ("over_final", "over_any")} for m in STRENGTHS}
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "seeds.csv", rows)
    write_csv(out / "trajectory.csv", records)
    write_json(out / "summary.json", dict(group=group, n=len(seeds), strengths=STRENGTHS,
                                         means=means, ewc_minus=differences,
                                         above_reference_counts=counts))
    print(group, out, "first-task checks passed", len(seeds))
    for m, table in means.items():
        print(m, round(table["mean_acc_pct"], 4), round(table["forgetting_pp"], 4))


if __name__ == "__main__":
    data = load_digits(return_X_y=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    for key in ("01", "02"):
        run_group(key, *data, ROOT / "outputs" / "03" / stamp / key)
