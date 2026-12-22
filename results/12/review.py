"""Recompute the study from the published scalar records. Uses the standard library."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("base", "anchor", "mean", "worst")
SEEDS = range(3)


def load(name, fields):
    table = {}
    with (ROOT / (name+".csv")).open() as f:
        for row in csv.DictReader(f):
            row = {k: (v if k in ("arm", "status") else float(v) if v else None)
                   for k, v in row.items()}
            key = tuple(row[k] for k in fields)
            assert key not in table, key
            assert row["arm"] in ARMS and row["seed"] in SEEDS
            assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
            table[key] = row
    return table


def export(name, rows):
    with (ROOT / (name+".csv")).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def check(x, y):
    assert math.isclose(x, y, rel_tol=1e-11, abs_tol=1e-11), (x, y)


def main():
    keys = ("seed", "arm")
    ev = load("blocks", keys+("task", "block"))
    st = load("stages", keys+("after",))
    tr = load("trajectory", keys+("after", "task"))
    scores = load("seeds", keys)
    assert list(map(len, (ev, st, tr, scores))) == [21870, 120, 660, 12]
    checks, rebuilt = [], {}
    for s in SEEDS:
        for j in (1, 2):
            for t in range(1, j+1):
                for k in ("pre_pct", "pre_loss", "accuracy_pct", "loss", "change"):
                    check(tr[s, "mean", j, t][k], tr[s, "worst", j, t][k])
        for b in range(1, 271):
            a, z = (ev[s, arm, 2, b] for arm in ("mean", "worst"))
            for field in ("radius", "step", "loss_change", "proxy_mean", "proxy_max", "tangent_max"):
                check(a[field], z[field])
            assert a["status"] == z["status"]
            check(z["shift"], 0)
            check(z["cosine"], 1)

        for arm in ARMS:
            for k in ("pre_pct", "pre_loss", "accuracy_pct", "loss"):
                check(tr[s, arm, 1, 1][k], tr[s, "base", 1, 1][k])
            time, accepts = 0., 0
            for t in range(1, 11):
                stage = st[s, arm, t]
                time += stage["seconds"]
                n = 270 if t > 1 and arm != "base" else 0
                assert stage["blocks"] == n
                batch = [ev[s, arm, t, b] for b in range(1, n+1)]
                for r in batch:
                    assert 0 < r["radius"] <= .03 and r["step"] > 0
                    assert r["proxy_max"] >= r["proxy_mean"] - 1e-14
                    if arm == "worst":
                        assert abs(r["gap"]) <= 1e-8 and 0 <= r["shift"] <= 2
                        assert abs(r["cosine"]) <= 1+1e-12 and r["tangent_max"] < 0
                    q = r["proxy_max" if arm == "worst" else "proxy_mean"]
                    expected = "mismatch" if abs(r["loss_change"]) > 1e-6 else (
                        "accept" if q < 0 else "proxy")
                    assert expected == r["status"]
                accepted = [r for r in batch if r["status"] == "accept"]
                assert stage["accepted"] == len(accepted)
                accepts += len(accepted)
                prior = [tr[s, arm, t, j] for j in range(1, t)]
                for r in prior+[tr[s, arm, t, t]]:
                    original = tr[s, arm, r["task"], r["task"]]
                    check(r["change"], r["loss"]-original["loss"])
                    for k in ("pre_pct", "pre_loss"):
                        check(r[k], original[k])
                checks.append(dict(
                    seed=s, arm=arm, after=t, blocks=n, accepted=len(accepted),
                    max_error=max((abs(r["loss_change"]) for r in accepted), default=None),
                    max_norm_error=max((abs(r["step"]-r["radius"]) for r in batch), default=None),
                    total_length=sum(r["step"] for r in accepted),
                    predicted_all_improve=sum(r["proxy_max"] < 0 for r in accepted),
                    max_gap=max((abs(r["gap"]) for r in batch), default=None) if arm=="worst" else None,
                    cosine=mean(r["cosine"] for r in batch) if arm=="worst" and n else None,
                    weight_l1=mean(r["shift"] for r in batch) if arm=="worst" and n else None,
                    old_acc=mean(r["accuracy_pct"] for r in prior) if prior else None,
                    old_change=mean(r["change"] for r in prior) if prior else None,
                    old_max=max((r["change"] for r in prior), default=None),
                    first_pct=tr[s, arm, t, 1]["accuracy_pct"],
                    new_pct=tr[s, arm, t, t]["accuracy_pct"]))
            acq = [tr[s, arm, j, j] for j in range(1, 11)]
            last = [tr[s, arm, 10, j] for j in range(1, 11)]
            old = last[:-1]
            peak = [max(tr[s, arm, i, j]["accuracy_pct"] for i in range(j, 10))
                    for j in range(1, 10)]
            q = dict(mean_damage=mean(r["change"] for r in old),
                     worst_damage=max(r["change"] for r in old),
                     worst_task=max(old, key=lambda r: r["change"])["task"],
                     old_loss=mean(r["loss"] for r in old),
                     acquired_loss=mean(r["loss"] for r in acq[:-1]),
                     final_pct=mean(r["accuracy_pct"] for r in last),
                     old_pct=mean(r["accuracy_pct"] for r in old),
                     new_pct=last[-1]["accuracy_pct"],
                     acquired_pct=mean(r["accuracy_pct"] for r in acq),
                     gain_pp=mean(r["accuracy_pct"]-r["pre_pct"] for r in acq),
                     forgetting_pp=mean(v-r["accuracy_pct"] for v, r in zip(peak, old)),
                     bwt_pp=mean(r["accuracy_pct"]-a["accuracy_pct"] for r, a in zip(old, acq)),
                     seconds=time, accepted=accepts)
            for k, v in q.items():
                check(v, scores[s, arm][k])
            rebuilt[s, arm] = q

    pairs = []
    saved = json.loads((ROOT/"summary.json").read_text())
    for left, right, main_metric in (("mean", "base", "mean_damage"),
                                     ("worst", "mean", "worst_damage"),
                                     ("mean", "anchor", "mean_damage")):
        contrast = f"{left}_minus_{right}"
        cols = [c for c in rebuilt[0, left] if c != "worst_task"]
        group = [dict(contrast=contrast, seed=s, **{
            k: rebuilt[s, left][k]-rebuilt[s, right][k] for k in cols}) for s in SEEDS]
        ref = saved[contrast]
        assert ref["metric"] == main_metric and len(ref["differences"]) == len(group)
        for r, d in zip(group, ref["differences"]):
            check(r[main_metric], d)
        avg = {k: mean(r[k] for r in group) for k in cols}
        check(avg[main_metric], ref["mean"])
        pairs.extend(group + [dict(contrast=contrast, seed="mean", **avg)])
        print(contrast, main_metric, avg[main_metric])
    export("pairs", pairs)
    export("checks", checks)
    print("verified", len(scores), len(st), len(tr), len(ev))


if __name__ == "__main__":
    main()
