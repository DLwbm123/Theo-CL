"""Reconstruct endpoint metrics from the public CSV files and audit paired steps."""
import csv
import json
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t as student

ROOT = Path(__file__).resolve().parent
METHODS = ("multi", "path", "scaled", "ridge", "truncated", "all_hard", "cut", "shuffle")
MEASURED = ("multi", "cut", "shuffle")
SEEDS = range(3)


def read(group, name, methods, fields):
    with (ROOT.parent / group / (name + ".csv")).open() as f:
        rows = {}
        for row in csv.DictReader(f):
            if row["method"] not in methods:
                continue
            idx = (row["method"], int(row["seed"]), *(int(row[k]) for k in fields))
            if idx in rows:
                raise ValueError(f"duplicate key {idx}")
            r = {k: float(v) for k, v in row.items() if v and k not in ("method", "selected")}
            if not all(map(isfinite, r.values())):
                raise ArithmeticError(idx)
            rows[idx] = r
    return rows


def near(a, b, tol=1e-8):
    if not isclose(a, b, abs_tol=tol, rel_tol=0):
        raise ArithmeticError((a, b))


def write(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def main():
    seed, stage, trace = {}, {}, {}
    diags = read("09", "diagnostics", MEASURED, ("after",))
    for folder, names in (("09", METHODS), ("06", ("gpm",)), ("08", ("drift",))):
        for target, name, dims in [(seed, "seeds", ()), (stage, "stages", ("after",)),
                                   (trace, "trajectory", ("after", "task"))]:
            target.update(read(folder, name, names, dims))
        if folder == "09":
            sizes = list(map(len, (seed, stage, trace, diags)))
            if sizes != [24, 240, 1320, 81]:
                raise ValueError(sizes)
    summary = json.loads((ROOT / "summary.json").read_text())
    near(summary["n"], len(SEEDS))
    obs = {}
    max_cost_error = max_excess = 0.
    for m in (*METHODS, "gpm", "drift"):
        for s in SEEDS:
            for key in ("pre_pct", "accuracy_pct", "train_loss", "delta"):
                near(trace[m, s, 1, 1][key], trace["gpm", s, 1, 1][key], 1e-7)
            acc, gain, peak = [], [], []
            over = 0
            for a in range(1, 11):
                row = stage[m, s, a]
                sum_delta = 0.
                for j in range(1, a+1):
                    t = trace[m, s, a, j]
                    own = trace[m, s, j, j]
                    near(t["delta"], t["train_loss"]-own["train_loss"])
                    near(t["pre_pct"], own["pre_pct"])
                    sum_delta += t["delta"]
                    if a < 10:
                        if j > len(peak):
                            peak.append(t["accuracy_pct"])
                        else:
                            peak[j-1] = max(peak[j-1], t["accuracy_pct"])
                    if m == "path" and a <= 2:
                        for key in ("accuracy_pct", "train_loss", "pre_pct", "delta"):
                            near(t[key], trace["multi", s, a, j][key], 1e-6)
                acc.append(own["accuracy_pct"])
                gain.append(acc[-1]-own["pre_pct"])
                near(acc[-1], row["acquired_pct"])
                near(gain[-1], row["gain_pp"])
                near(row["old_sum"], sum_delta)
                near(row["reference"], .05*(a-1))
                over += int(sum_delta > row["reference"]+1e-6)
                if m == "path" and a <= 2:
                    near(row["cost"], stage["multi", s, a]["cost"], 1e-6)
                if m in (*MEASURED, "path", "truncated"):
                    max_excess = max(max_excess, row["cost"]-row["reference"])
                    if not -1e-6 <= row["cost"] <= row["reference"]+1e-5:
                        raise ArithmeticError((m, s, a))
                if a > 1 and m in MEASURED:
                    item = diags[m, s, a]
                    near(item["steps"], 27000)
                    near(item["net"], row["cost"]-stage[m, s, a-1]["cost"])
                    for kind in ("raw", "accepted"):
                        near(item[kind+"_change"], item[kind+"_a"]+item[kind+"_z"])
                    max_cost_error = max(max_cost_error, abs(item["accepted_change"]-item["net"]))
                    near(item["accepted_change"], item["net"], 1e-6)
                    counts = diags["cut", s, a]["beneficial"] if m != "multi" else 0
                    near(item["removed"], counts)
                    if m == "cut":
                        near(item["removed_energy"], item["beneficial_protected_energy"])
            last = [trace[m, s, 10, j]["accuracy_pct"] for j in range(1, 11)]
            initial = [trace[m, s, 5, j]["accuracy_pct"] for j in range(1, 6)]
            metrics = dict(final_pct=mean(last), new_pct=last[-1], old_pct=mean(last[:-1]),
                           acquired_pct=mean(acc), gain_pp=mean(gain),
                           forgetting_pp=mean(peak)-mean(last[:-1]),
                           bwt_pp=mean(last[:-1])-mean(acc[:-1]), old_loss_delta=sum_delta/9,
                           over_steps=over, early_pct=mean(acc[:5]), late_pct=mean(acc[5:]),
                           first5_drop_pp=mean(initial)-mean(last[:5]))
            for key, val in metrics.items():
                if key in seed[m, s]:
                    near(val, seed[m, s][key])
            obs[m, s] = metrics
        for key, val in summary["means"][m].items():
            near(val, mean(obs[m, s][key] for s in SEEDS))
    pairs = []
    for name, details in summary["effects"].items():
        left, right = name.split("_minus_")
        for key, stats in details.items():
            diffs = [obs[left, s][key]-obs[right, s][key] for s in SEEDS]
            mu = mean(diffs)
            width = student.ppf(.975, 2) * stdev(diffs) / sqrt(3)
            for measured, published in zip((mu, mu-width, mu+width),
                                           [stats["mean"], *stats["ci95"]], strict=True):
                near(measured, published)
            pairs.append(dict(left=left, right=right, metric=key, seed0=diffs[0],
                              seed1=diffs[1], seed2=diffs[2], mean=mu, lower=mu-width, upper=mu+width))
    write(ROOT / "paired.csv", pairs)
    totals = []
    for m in MEASURED:
        rows = [r for (method, _, _), r in diags.items() if method == m]
        q = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("seed", "after")}
        up = sum(stage[m, s, a]["old_sum"] > stage[m, s, a-1]["old_sum"]
                 for s in SEEDS for a in range(2, 11))
        totals.append(dict(method=m, **q, positive_proxy=sum(r["net"] > 0 for r in rows),
                           positive_loss=up, removed_fraction=q["removed_energy"]/q["raw_energy"]))
    write(ROOT.parent / "10" / "totals.csv", totals)
    print("checked", sizes, "paired metrics", len(pairs))
    print("max cost error", max_cost_error, "max budget excess", max_excess)


if __name__ == "__main__":
    main()
