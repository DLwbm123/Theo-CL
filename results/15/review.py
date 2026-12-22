"""Check decisions, trajectory reconstruction and all terms of the KL difference. Python standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("shared", "pair", "guard", "other")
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
    n = (t-1)*(2 if arm=="guard" else 1)
    for r in batch:
        assert 0 < r["radius"] <= .03 and r["step"]>0 and 1 <= r["top"]<=n
        assert r["mean_q"] <= r["max_q"]+1e-13 and r["total_q"] <= r["max_q"]+1e-13
        assert 1 <= r["active"] <= n and abs(r["gap"]) <= 1e-7
        assert 0 < r["weight_max"] <= 1+1e-12
        decision = "mismatch" if abs(r["train_change"])>1e-6 else (
            "proxy" if r["total_q"]>=0 else "accept")
        assert r["status"]==decision
    accepted = [r for r in batch if r["status"]=="accept"]
    assert stage["blocks"]==len(batch) and stage["accepted"]==len(accepted)
    row = dict(seed=s, arm=arm, after=t, accepted=len(accepted),
               length=sum(r["step"] for r in accepted),
               increase_some=sum(r["max_q"]>0 for r in accepted),
               avg_active=mean(r["active"] for r in accepted) if accepted else None,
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


TERMS = ("held_minus_unused", "unused_minus_used", "finite", "cross", "factor", "aggregation")


def compare(ev, tr, checks):
    errors = {s: [] for s in SEEDS}
    diffs = {s: [] for s in SEEDS}
    for r in read("../14/blocks"):
        if r["arm"]!="total":
            continue
        s = r["seed"]
        row = ev[s, "shared", r["task"], r["block"]]
        assert row["status"] == r["status"]
        errors[s].append(max(abs(row[k]-r[k]) for k in ("radius", "high", "step",
                             "train_change", "mean_q", "max_q", "total_q")))
    for r in read("../14/trajectory"):
        if r["arm"]!="total":
            continue
        s = r["seed"]
        row = tr[s, "shared", r["after"], r["task"]]
        diffs[s].append(max(abs(row[k]-r[k]) for k in ("accuracy_pct", "loss", "pre_pct",
                            "pre_loss", "change", "held_kl", "proxy")))
    for s in SEEDS:
        assert len(errors[s])==2430 and len(diffs[s])==55
        assert max(max(errors[s]), max(diffs[s]))<=1e-7 and checks[s,]["mismatches"]==0
        check(max(errors[s]), checks[s,]["block_error"])
        check(max(diffs[s]), checks[s,]["boundary_error"])


def parts(row, ref):
    arm = row["arm"]
    for k in ("held_kl", "change", "proxy"):
        check(row[k], ref[k])
    a, b, left, right = [row[k] for k in ("q_a", "q_b", "q_left", "q_right")]
    q = {"shared": a, "other": b, "pair": (left+right)/2, "guard": max(left,right)}[arm]
    check(q, row["proxy"])
    v, unused, ka, kb = [row[k] for k in ("held_kl", "kl_c", "kl_a", "kl_b")]
    full, diag = row["full_ggn"], row["within_ggn"]
    assert min(v, unused, ka, kb, full, diag, a, b, left, right)>=-1e-12
    km, qm = (kb, b) if arm=="other" else (ka, a)
    terms = (v-unused, unused-km, km-full, full-diag, diag-qm, qm-q)
    for k, value in zip(TERMS, terms):
        check(row[k], value)
    check(v-q, sum(terms))
    check(row["error"], v-q-sum(terms))
    return dict(held_kl=v, proxy=q, diff=v-q, kl_a=ka, kl_b=kb, kl_c=unused,
                c_minus_a=unused-ka, c_minus_b=unused-kb, **dict(zip(TERMS, terms)))


def breakdown(tr, components):
    results = []
    for s in SEEDS:
        for arm in ARMS:
            for t in range(2,11):
                rows = [components[s,arm,t,j] for j in range(1,t)]
                estimates = [parts(r, tr[s,arm,t,r["task"]]) for r in rows]
                average = {k: mean(v[k] for v in estimates) for k in estimates[0]}
                check(average["diff"], sum(average[k] for k in TERMS))
                worst = max(rows, key=lambda r: r["change"])
                results.append(dict(seed=s, arm=arm, after=t, **average,
                                    worst_task=int(worst["task"]), worst_damage=worst["change"],
                                    worst_kl=worst["held_kl"], worst_proxy=worst["proxy"]))
    return results


def main():
    ev = load("blocks", "seed arm task block", 29160)
    st = load("stages", "seed arm after", 120)
    tr = load("trajectory", "seed arm after task", 660)
    sd = load("seeds", "seed arm", 12)
    checks = load("checks", "seed", 3)
    components = load("components", "seed arm after task", 540)
    compare(ev, tr, checks)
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
    assert len(pairs)==40
    per_stage = breakdown(tr, components)
    save("boundaries", boundaries)
    save("pairs", pairs)
    save("breakdown", per_stage)
    print("verified", len(sd), len(st), len(tr), len(ev), len(components), len(pairs))


if __name__ == "__main__":
    main()
