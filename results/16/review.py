"""Rebuild decisions, trajectories and moment coverage from the published scalars. Python standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("iso", "matched", "adaptive", "iso_max", "adaptive_max")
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
    worst = arm.endswith("_max")
    for r in batch:
        assert 0 < r["radius"] <= .03 and r["step"]>0 and 1 <= r["top"]<=n
        assert r["mean_q"] <= r["max_q"]+1e-13 and r["total_q"] <= r["max_q"]+1e-13
        if worst:
            assert 1 <= r["active"] <= n and abs(r["gap"]) <= 1e-7
        else:
            assert r["active"] is None and r["gap"] is None
        decision = "mismatch" if abs(r["train_change"])>1e-6 else (
            "proxy" if r["total_q" if worst else "mean_q"]>=0 else "accept")
        assert r["status"]==decision
    accepted = [r for r in batch if r["status"]=="accept"]
    assert stage["blocks"]==len(batch) and stage["accepted"]==len(accepted)
    row = dict(seed=s, arm=arm, after=t, accepted=len(accepted),
               length=sum(r["step"] for r in accepted),
               increase_some=sum(r["max_q"]>0 for r in accepted),
               avg_active=mean(r["active"] for r in accepted) if worst and accepted else None,
               increase_mean=sum(r["mean_q"]>0 for r in accepted),
               max_step_error=max((abs(r["radius"]-r["step"]) for r in batch), default=None),
               max_loss_error=max((abs(r["train_change"]) for r in accepted), default=None),
               max_gap=max((abs(r["gap"]) for r in batch if r["gap"] is not None), default=None))
    cols = {}
    for key in ("proxy", "held_kl", "change"):
        values = [r[key] for r in old]
        cols[key+"_task"] = int(max(old, key=lambda r: r[key])["task"]) if old else None
        cols[key+"_max"] = max(values) if old else None
        cols[key+"_avg"] = mean(values) if old else None
        cols[key+"_range"] = max(values)-min(values) if old else None
    if old:
        end = batch[-1]
        check(end["before_avg"]+(end["mean_q"] if end["status"]=="accept" else 0.), cols["proxy_avg"])
        check(end["before_max"]+(end["total_q"] if end["status"]=="accept" else 0.), cols["proxy_max"])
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


def same_start(ev, tr):
    for s in SEEDS:
        for arm in ("iso", "adaptive"):
            for b in range(1, 271):
                a, m = (ev[s, v, 2, b] for v in (arm, arm+"_max"))
                assert a["status"]==m["status"]
                for k in ("radius", "before_avg", "before_max", "step", "train_change",
                          "mean_q", "max_q", "total_q"):
                    check(a[k], m[k])
            for t, j in ((1, 1), (2, 1), (2, 2)):
                a, m = (tr[s, v, t, j] for v in (arm, arm+"_max"))
                for k in ("loss", "accuracy_pct", "change", "held_kl", "proxy"):
                    check(a[k], m[k])


def compare_moments(tr, coverage, moments):
    aggregate = []
    for s in SEEDS:
        for arm in ARMS:
            for t in range(2, 11):
                group = []
                inside = [0]*3
                for j in range(1, t):
                    key = (s, arm, t, j)
                    r = coverage[key]
                    layers = [moments[key+(i,)] for i in range(1, 4)]
                    for i, (v, dim) in enumerate(zip(layers, (784, 100, 100))):
                        assert v["dim"]==dim and v["distance"]>=0 and v["rho"]>=0
                        for k in ("distance", "rho"):
                            check(v[k], moments[s,arm,10,j,i+1][k])
                        assert v["base"]>=-1e-10 and v["held_input"]>=-1e-10
                        assert v["base"]<=v["iso"]+1e-8 and v["iso"]<=v["adaptive"]+1e-8
                        if v["distance"]<=v["rho"]:
                            inside[i] += 1
                            assert v["held_input"] <= v["adaptive"]+1e-8
                    for k in ("base", "held_input", "iso", "adaptive"):
                        check(r[k], sum(v[k] for v in layers))
                    for k in ("change", "proxy", "held_kl"):
                        check(r[k], tr[key][k])
                    assert min(r["kl_a"],r["kl_c"])>=-1e-10
                    error = r["iso" if arm.startswith("iso") else "adaptive"] - r["proxy"]
                    check(error, r["balance_error"])
                    assert abs(error)<=1e-8
                    group.append(r)
                peak = max(group, key=lambda r: r["change"])
                agg = dict(seed=s, arm=arm, after=t, count=t-1,
                           inside_1=inside[0], inside_2=inside[1], inside_3=inside[2],
                           worst_task=int(peak["task"]), proxy_task=int(max(
                               group, key=lambda r: r["proxy"])["task"]))
                for k in ("base", "held_input", "iso", "adaptive", "kl_a", "kl_c",
                          "held_kl", "change", "proxy"):
                    agg[k] = mean(r[k] for r in group)
                    agg["worst_"+k] = peak[k]
                for q in ("base", "iso", "adaptive"):
                    for y in ("held_input", "held_kl"):
                        agg[q+"_covers_"+y] = sum(r[y]<=r[q]+1e-8 for r in group)
                agg["c_minus_a"] = agg["kl_c"]-agg["kl_a"]
                aggregate.append(agg)
    return aggregate


def geometry(moments):
    """Angles use the same B in both contractions. These are descriptive ratios."""
    data = []
    for s in SEEDS:
        for arm in ARMS:
            for i in (1,2,3):
                rows = [moments[s,arm,10,j,i] for j in range(1,10)]
                ratios = [(r["held_input"]-r["base"])/(r["adaptive"]-r["base"]) for r in rows]
                scales = [r["distance"]/r["rho"] for r in rows]
                cosines = [u/v for u,v in zip(ratios,scales)]
                assert max(map(abs,cosines)) <= 1+1e-8
                data.append(dict(seed=s, arm=arm, layer=i, relative_distance=mean(scales),
                                 cosine=mean(cosines), relative_change=mean(ratios),
                                 inside=sum(d<=1 for d in scales),
                                 extra=mean(r["adaptive"]-r["base"] for r in rows)))
    return data


def main():
    ev = load("blocks", "seed arm task block", 36450)
    st = load("stages", "seed arm after", 150)
    tr = load("trajectory", "seed arm after task", 825)
    sd = load("seeds", "seed arm", 15)
    coverage = load("coverage", "seed arm after task", 675)
    moments = load("moments", "seed arm after task layer", 2025)
    same_start(ev, tr)
    summary = json.loads((ROOT/"summary.json").read_text())
    scores = {(r["seed"], arm): r for arm, study in (("base","12"), ("mean","14"), ("total","14"))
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
    assert len(pairs)==40
    per_stage = compare_moments(tr, coverage, moments)
    save("boundaries", boundaries)
    save("pairs", pairs)
    save("diagnostics", per_stage)
    save("geometry", geometry(moments))
    print("verified", len(sd), len(st), len(tr), len(ev), len(coverage), len(moments), len(pairs))


if __name__ == "__main__":
    main()
