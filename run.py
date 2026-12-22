"""Run one predeclared Digits group and save auditable, per-seed results."""

import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.stats import t
from sklearn.datasets import load_digits

from theo_cl.digits import audit_choices, evaluate, make_tasks, train
from theo_cl.online import Policy

PROTOCOL = Path(__file__).with_name("configs") / "protocol.json"


def paired(a, b):
    """The sampling unit is a paired seed, not a task or compression point."""
    d = np.subtract(a, b)
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return dict(mean=mean, ci95=None)
    half = float(t.ppf(.975, n-1) * d.std(ddof=1) / np.sqrt(n))
    return dict(mean=mean, ci95=[mean-half, mean+half])


def summarize(rows, anchors, methods):
    results = {"means": {}, "paired_vs_top": {}}
    groups = {m: {row["seed"]: row for row in rows if row["method"] == m} for m in methods}
    metrics = [k for k in rows[0] if k not in ("method", "seed")]
    for name, group in groups.items():
        results["means"][name] = {
            k: float(np.mean([r[k] for r in group.values()])) for k in metrics
        }
    for name in ("repair", "choose"):
        if name in groups and "top" in groups:
            test, top = groups[name], groups["top"]
            if test.keys() != top.keys():
                raise ValueError("incomplete pairing across seeds")
            results["paired_vs_top"][name] = {
                k: paired([test[s][k] for s in top], [top[s][k] for s in top])
                for k in metrics if k not in ("curvature_bytes", "train_seconds")
            }
    if anchors:
        results["anchors"] = {
            "count": len(anchors), "repaired": sum(r["selected"] == "repair" for r in anchors),
            **{k: float(np.mean([r[k] for r in anchors])) for k in
               ("rho_top", "rho_repair", "rho_selected", "delta_rho", "delta_drop", "delta_old")},
        }
    return results


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(config, group, out):
    spec = config["groups"][group]
    methods = config["methods"]
    if spec["count"] < 1 or spec["start"] < 0 or not methods or len(set(methods)) != len(methods):
        raise ValueError("need a non-empty seed interval and unique methods")
    X, labels = load_digits(return_X_y=True)
    out.mkdir(parents=True, exist_ok=False)
    env = {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "joblib",
                                  "threadpoolctl", "cloudpickle")}
    write_json(out / "run.json", {"group": group, "protocol": config,
                                 "python": platform.python_version(), "packages": env})
    rows, trajectories, anchors = [], [], []
    for seed in range(spec["start"], spec["start"] + spec["count"]):
        tasks = make_tasks(X, labels, seed, **config["data"])
        for method in methods:
            policy = Policy(method=method, **config["policy"])
            trace, elapsed = train(tasks, policy)
            summary, records = evaluate(tasks, trace)
            rows.append(dict(seed=seed, method=method, **summary, train_seconds=elapsed))
            trajectories.extend(dict(seed=seed, method=method, **r) for r in records)
            if method == "choose":
                anchors.extend(dict(seed=seed, **r) for r in audit_choices(tasks, trace))
    summary = summarize(rows, anchors, methods)
    write_csv(out / "seeds.csv", rows)
    write_csv(out / "trajectory.csv", trajectories)
    if anchors:
        write_csv(out / "anchors.csv", anchors)
    # A missing summary signals an incomplete run.
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", help="00 = smoke, 01 = pilot, 02 = replication")
    parser.add_argument("--config", type=Path, default=PROTOCOL)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.group not in config["groups"] or not args.group.isdecimal():
        parser.error("unknown numeric group")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = Path("outputs") / args.group / stamp
    result = run(config, args.group, out)
    print(f"{config['groups'][args.group]['purpose']}  {out}")
    for name, row in result["means"].items():
        print(f"{name:8}  final {row['mean_acc_pct']:.3f}%  "
              f"acquisition {row['acquisition_pct']:.3f}%  "
              f"forgetting {row['forgetting_pp']:+.3f} pp")


if __name__ == "__main__":
    main()
