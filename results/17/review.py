"""Rebuild decisions, trajectories and response calibration from the published scalars. Python standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("response", "flat", "rescale", "direct")
SEEDS = range(3)


def read(stem):
    with (ROOT/(stem+".csv")).open() as f:
        for raw in csv.DictReader(f):
            yield {k: v if k in ("arm", "status") else float(v) if v else None
                   for k, v in raw.items()}


def load(stem, keys, n):
    data = {}
    for r in read(stem):
        key = tuple(r[k] for k in keys.split())
        assert key not in data and r["seed"] in SEEDS
        assert all(math.isfinite(v) for v in r.values() if isinstance(v, float))
        data[key] = r
    assert len(data)==n
    return data


def save(name, data):
    with (ROOT/(name+".csv")).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=data[0].keys())
        out.writeheader()
        out.writerows(data)


def check(a, b, tol=1e-10):
    if not abs(a-b) <= tol:
        raise ValueError((a, b))


def boundary(s, arm, t, batch, stage, old):
    n = t-1
    for r in batch:
        assert 0 < r["radius"] <= .03 and r["step"]>0 and 1 <= r["top"]<=n
        assert r["mean_q"] <= r["max_q"]+1e-13 and r["total_q"] <= r["max_q"]+1e-13
        assert r["active"] is None and r["gap"] is None
        decision = "mismatch" if abs(r["train_change"])>1e-6 else (
            "proxy" if r["mean_q"]>=0 else "accept")
        assert r["status"]==decision
    accepted = [r for r in batch if r["status"]=="accept"]
    assert stage["blocks"]==len(batch) and stage["accepted"]==len(accepted)
    row = dict(seed=s, arm=arm, after=t, accepted=len(accepted),
               length=sum(r["step"] for r in accepted),
               increase_some=sum(r["max_q"]>0 for r in accepted),
               increase_mean=sum(r["mean_q"]>0 for r in accepted),
               max_step_error=max((abs(r["radius"]-r["step"]) for r in batch), default=None),
               max_loss_error=max((abs(r["train_change"]) for r in accepted), default=None))
    cols = {}
    for key in ("proxy", "held_kl", "change"):
        values = [r[key] for r in old]
        cols[key+"_task"] = int(max(old, key=lambda r: r[key])["task"]) if old else None
        cols[key+"_max"] = max(values) if old else None
        cols[key+"_avg"] = mean(values) if old else None
        cols[key+"_range"] = max(values)-min(values) if old else None
    if old:
        end = batch[-1]
        check(end["high"]+(end["total_q"] if end["status"]=="accept" else 0.), cols["proxy_max"])
    return dict(**row, **cols)


def recompute(s, arm, tr, st, ev, boundaries):
    for t in range(1, 11):
        old = [tr[s, arm, t, j] for j in range(1, t)]
        for r in old+[tr[s, arm, t, t]]:
            a = tr[s, arm, r["task"], r["task"]]
            check(r["change"], r["loss"]-a["loss"])
            check(r["pre_pct"], a["pre_pct"])
            check(r["pre_loss"], a["pre_loss"])
            assert r["held_kl"]>=-1e-12 and r["proxy"]>=-1e-12
            if r==a:
                check(r["held_kl"], 0)
                check(r["proxy"], 0)
        batch = [ev[s, arm, t, b] for b in range(1, 271)] if t>1 else []
        boundaries.append(boundary(s, arm, t, batch, st[s, arm, t], old))
    acq = [tr[s, arm, j, j] for j in range(1, 11)]
    last = [tr[s, arm, 10, j] for j in range(1, 11)]
    old = last[:-1]
    peak = [max(tr[s, arm, i, j]["accuracy_pct"] for i in range(j, 10)) for j in range(1, 10)]
    return dict(mean_damage=mean(r["change"] for r in old),
                worst_damage=max(r["change"] for r in old),
                worst_task=int(max(old, key=lambda r: r["change"])["task"]),
                old_loss=mean(r["loss"] for r in old),
                acquired_loss=mean(r["loss"] for r in acq[:-1]),
                final_pct=mean(r["accuracy_pct"] for r in last),
                old_pct=mean(r["accuracy_pct"] for r in old), new_pct=last[-1]["accuracy_pct"],
                acquired_pct=mean(r["accuracy_pct"] for r in acq),
                gain_pp=mean(r["accuracy_pct"]-r["pre_pct"] for r in acq),
                forgetting_pp=mean(p-r["accuracy_pct"] for p, r in zip(peak, old)),
                bwt_pp=mean(r["accuracy_pct"]-a["accuracy_pct"] for r, a in zip(old, acq)),
                seconds=sum(st[s, arm, t]["seconds"] for t in range(1, 11)),
                accepted=sum(st[s, arm, t]["accepted"] for t in range(1, 11)))


def calibrations(anchors):
    table = []
    for s in SEEDS:
        for arm in ARMS:
            for i, dim in enumerate((784, 100, 100), 1):
                rows = [anchors[s, arm, j, i] for j in range(1,10)]
                start = anchors[s, ARMS[0], 1, i]
                for k in start:
                    if k!="arm":
                        check(rows[0][k], start[k], 1e-8)
                for r in rows:
                    assert r["dim"]==dim and 0<=r["avg"]<=r["peak"]<1
                    assert r["original"]>0 and r["held"]>0 and r["extra"]>=0
                    check(r["corrected"]-r["original"], r["extra"])
                    for a in ARMS:
                        check(r["target_"+a],r["corrected"],1e-8)
                        assert r["norm_"+a]+1e-8 >= r["norm_response"] >= 0
                    for k in r:
                        if k.endswith("_error"):
                            assert 0<=r[k]<=1e-8
                agg = dict(seed=s, arm=arm, layer=i, n=len(rows))
                for k in ("original", "corrected", "held", "peak", "avg", "extra"):
                    agg[k] = mean(r[k] for r in rows)
                for k in ("original", "corrected"):
                    agg[k+"_mare"] = mean(abs(r[k]/r["held"]-1) for r in rows)
                agg["better"] = sum(abs(r["corrected"]-r["held"])<abs(r["original"]-r["held"])
                                    for r in rows)
                table.append(agg)
    return table


def compare_moments(tr, coverage, moments):
    table = []
    formulas = ("original",)+ARMS+("held_input",)
    for s in SEEDS:
        for arm in ARMS:
            for t in range(2,11):
                group = []
                for j in range(1,t):
                    key = (s,arm,t,j)
                    r = coverage[key]
                    layers = [moments[key+(i,)] for i in range(1,4)]
                    for v in layers:
                        assert -1e-8<=v["cosine"]<=1+1e-8
                        assert min(v["original"],v["held_input"])>=-1e-8
                        assert all(v[a]>=v["original"]-1e-8 for a in ARMS)
                    for k in formulas:
                        check(sum(v[k] for v in layers), r[k])
                    for k in ("proxy", "held_kl", "change"):
                        check(tr[key][k], r[k])
                    check(r[arm]-r["proxy"],r["balance_error"])
                    assert abs(r["balance_error"])<=1e-8
                    assert min(r["kl_a"],r["kl_c"])>=-1e-10
                    group.append(r)
                peak = max(group,key=lambda r:r["change"])
                agg = dict(seed=s, arm=arm, after=t, n=len(group), worst_task=int(peak["task"]))
                for k in ("kl_a","kl_c","held_kl","proxy","change")+formulas:
                    agg[k] = mean(r[k] for r in group)
                    agg["worst_"+k] = peak[k]
                agg["c_minus_a"] = agg["kl_c"]-agg["kl_a"]
                for k in formulas:
                    for y in ("held_input","held_kl"):
                        agg[k+"_mae_"+y] = mean(abs(r[k]-r[y]) for r in group)
                    agg[k+"_top"] = int(max(group,key=lambda r:r[k])["task"])
                table.append(agg)
    return table


def main():
    ev = load("blocks", "seed arm task block", 29160)
    st = load("stages", "seed arm after", 120)
    tr = load("trajectory", "seed arm after task", 660)
    sd = load("seeds", "seed arm", 12)
    coverage = load("coverage", "seed arm after task", 540)
    moments = load("moments", "seed arm after task layer", 1620)
    anchors = load("anchors", "seed arm task layer", 324)
    cal = calibrations(anchors)
    summary = json.loads((ROOT/"summary.json").read_text())
    scores = {(r["seed"], arm): r for arm, study in (("base","12"), ("mean","14"))
              for r in read("../"+study+"/seeds") if r["arm"]==arm}
    boundaries, pairs = [], []
    for s in SEEDS:
        for arm in ARMS:
            row = recompute(s, arm, tr, st, ev, boundaries)
            scores[s,arm] = row
            for k, value in row.items():
                check(value, sd[s,arm][k])
    for name, ref in summary.items():
        left, right = name.split("_minus_")
        cols = [k for k in scores[0,left] if k!="worst_task"]
        group = [dict(contrast=name, seed=s, **{
            k: scores[s,left][k]-scores[s,right][k] for k in cols}) for s in SEEDS]
        avg = {k: mean(r[k] for r in group) for k in cols}
        for k in ("mean_damage", "worst_damage", "final_pct"):
            for r, value in zip(group, ref[k]["differences"], strict=True):
                check(r[k], value)
            check(avg[k], ref[k]["mean"])
        pairs.extend(group+[dict(contrast=name, seed="mean", **avg)])
    assert len(pairs)==44
    per_stage = compare_moments(tr, coverage, moments)
    save("boundaries", boundaries)
    save("pairs", pairs)
    save("diagnostics", per_stage)
    save("calibration", cal)
    print("verified", len(sd), len(st), len(tr), len(ev), len(anchors), len(coverage), len(moments), len(pairs))


if __name__ == "__main__":
    main()
