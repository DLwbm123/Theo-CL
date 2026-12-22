"""Independently score the public matched candidates. Only NumPy is required."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS = range(3)
PROXIES = ("layer", "loss", "quadratic")
RULES = tuple(f"{p}_{op}" for p in PROXIES for op in ("mean", "max"))
SPLITS = {"all": range(2, 11), "one": [2], "many": range(3, 11)}


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def export(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def state(row):
    return tuple(int(row[k]) for k in ("seed", "task", "epoch"))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify():
    states, choices, pools, boundaries = [
        load(ROOT / (stem+".csv")) for stem in ("states", "choices", "candidates", "boundaries")]
    summary = json.loads((ROOT / "summary.json").read_text())
    keys = {(s, t, e) for s in SEEDS for t in range(2, 11) for e in range(5)}
    check(len(states) == len(keys) and {state(r) for r in states} == keys, "states")
    recorded = {(state(row), row["rule"]): row for row in choices}
    check(len(choices) == len(recorded) == 810, "choices")
    previous = {(int(r["seed"]), int(r["after"])): float(r["cost"])
                for r in load(ROOT.parent / "09" / "stages.csv") if r["method"] == "multi"}
    check(len(boundaries) == 30 and
          {(int(r["seed"]), int(r["task"])) for r in boundaries} == previous.keys(), "boundaries")
    for row in boundaries:
        s, t = int(row["seed"]), int(row["task"])
        ref, value = previous[s, t], float(row["cost"])
        np.testing.assert_allclose([float(row["reference_cost"]), float(row["cost_difference"])],
                                   [ref, value-ref], rtol=0, atol=1e-12)
        check(-1e-6 <= value <= .05*(t-1)+1e-5 and
              0 <= float(row["direct_error"]) <= 1e-8, (s, t))
    groups = defaultdict(list)
    for row in pools:
        groups[state(row)].append(row)
    check(groups.keys() == keys, "pool keys")
    rebuilt, audits = [], []
    for row in states:
        k = state(row)
        s, t, e = k
        n = t-1
        batch = sorted(groups[k], key=lambda x: int(x["candidate"]))
        size = int(row["candidates"])
        check([int(r["candidate"]) for r in batch] == list(range(size)), k)
        # All nonzero tangent slots were retained. At epoch zero the most recent
        # layer anchor is exactly current and contributes one zero slope.
        width = n + int(n > 1)
        check(size == 2*(4*width+1-int(e == 0)), ("slots", k))
        for r in batch:
            for name in (*PROXIES, "old"):
                check(all(bool(r[name+str(i)]) == (i <= n) for i in range(1, 10)), k)
        def matrix(name):
            return np.array([[float(z[name+str(j)]) for j in range(1, n+1)] for z in batch])
        def col(key):
            return np.array([float(r[key]) for r in batch])
        actual, linear, held = map(col, ("matched_gain", "linear_gain", "heldout_gain"))
        check(all(np.isfinite(x).all() for x in (actual, linear, held)), k)
        error = np.max(np.abs(actual-float(row["target"])))
        check(float(row["target"]) > 0 and 0 < float(row["radius"]) <= .03 and
              0 <= int(row["halves"]) <= 12 and error <= 1e-8 and
              0 <= float(row["norm_error"]) <= 1e-8, k)
        old = matrix("old")
        avg, worst = old.mean(axis=1), old.max(axis=1)
        np.testing.assert_allclose([error, avg.min(), avg.max(), worst.min(), worst.max(), held.mean()],
                                   [float(row[f]) for f in ("gain_error", "mean_min", "mean_max",
                                                            "worst_min", "worst_max", "uniform_gain")],
                                   atol=1e-12, rtol=0)
        common = dict(seed=s, task=t, epoch=e)
        picks = {}
        for name in PROXIES:
            vals = matrix(name)
            check(np.isfinite(vals).all(), (k, name))
            for mode, aggregate in [("mean", vals.mean(1)), ("max", vals.max(1))]:
                rule = f"{name}_{mode}"
                winner = int(aggregate.argmin())
                picks[rule] = winner
                ref = recorded[k, rule]
                check(winner == int(ref["candidate"]) and
                      int(ref["worst_task"]) == old[winner].argmax()+1, (k, rule))
                result = dict(heldout_gain=held[winner], mean_delta=avg[winner],
                              max_delta=worst[winner], mean_regret=avg[winner]-avg.min(),
                              max_regret=worst[winner]-worst.min(),
                              mean_vs_uniform=avg[winner]-avg.mean(),
                              max_vs_uniform=worst[winner]-worst.mean())
                np.testing.assert_allclose(list(result.values()), [float(ref[a]) for a in result],
                                           atol=1e-12, rtol=0)
                rebuilt.append(dict(**common, rule=rule, **result))
            if n == 1:
                check(picks[name+"_mean"] == picks[name+"_max"], k)
        # Post hoc diagnostics. Never construct a training choice from held-out scores.
        z = matrix("loss")
        b = z-matrix("quadratic")
        neg_pool = size//2 + 3*width-1-int(e == 0)
        j = picks["loss_max"]
        audits.append(dict(**common, linear_range=np.ptp(linear), heldout_range=np.ptp(held),
                           worst_range=np.ptp(worst), mean_range=np.ptp(avg),
                           worst_min=worst.min(), mean_min=avg.min(), uniform_worst=worst.mean(),
                           uniform_mean=avg.mean(), uniform_gain=held.mean(),
                           loss_same=int(j == picks["loss_mean"]), layer_same=int(picks["layer_max"] == picks["layer_mean"]),
                           score_gap=np.diff(np.sort(z.max(1)))[0], same_slope=int(b.max(1).argmin() == j),
                           same_mean_slope=int(b.mean(1).argmin() == picks["loss_mean"]),
                           same_negative_pooled_slope=int(neg_pool == j),
                           old_optima_differ=int(avg.argmin() != worst.argmin()),
                           worst_at_mean_optimum=worst[avg.argmin()],
                           mean_at_worst_optimum=avg[worst.argmin()],
                           all_old_improve=int(worst[j] < 0), candidate_can_improve_all=int(worst.min() < 0),
                           correct_worst_id=int(old[j].argmax() == z[j].argmax()),
                           new_and_old_improve=int(held[j] > 0 and worst[j] < 0),
                           pair_win=int(worst[j] < worst[picks["layer_max"]])))
    rows = []
    for split, tasks in SPLITS.items():
        for rule in RULES:
            for s in SEEDS:
                sample = [r for r in rebuilt if r["task"] in tasks and r["rule"] == rule and r["seed"] == s]
                totals = {m: mean(r[m] for r in sample) for m in result}
                check(len(sample) == 5*len(tasks), (split, rule, s))
                np.testing.assert_allclose(list(totals.values()),
                                           [summary[split][rule][k][s] for k in totals], atol=1e-12, rtol=0)
                rows.append(dict(split=split, rule=rule, seed=s, states=len(sample), **totals))
    export("by_seed.csv", rows)
    export("checks.csv", audits)
    print("states, choices, candidates, boundaries", len(states), len(choices), len(pools), len(boundaries))
    print("maximum recorded errors", max(float(r["gain_error"]) for r in states),
          max(float(r["norm_error"]) for r in states), max(abs(float(r["cost_difference"])) for r in boundaries))
    print("worst task frequencies", Counter(int(r["worst_task"]) for r in choices if r["rule"] == "loss_max"))


if __name__ == "__main__":
    verify()
