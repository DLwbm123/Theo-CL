"""Reconstruct all endpoint metrics and scalar decisions. Python standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("layer", "mean", "local", "total")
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


def compare_second(s, ev, tr, ref, endpoints, checks):
    fields = (("radius", "radius"), ("step", "proposed_step"),
              ("mean_q", "proposed_q"), ("train_change", "proposed_train_change"))
    errors = []
    for b in range(1, 271):
        z, r = ev[s, "mean", 2, b], ref[s, b]
        assert z["status"]==r["status"]
        errors.extend(abs(z[k]-r[col]) for k, col in fields)
        for arm in ("local", "total"):
            other = ev[s, arm, 2, b]
            assert z["status"]==other["status"]
            for k in ("step", "train_change", "mean_q", "max_q", "total_q", "high"):
                check(z[k], other[k])
    prior = endpoints[s]
    old, new = [tr[s, "mean", 2, j] for j in (1, 2)]
    diff = max(abs(old["loss"]-prior["old_final"]), abs(old["accuracy_pct"]-prior["old_pct"]),
               abs(new["accuracy_pct"]-prior["new_pct"]))
    for arm in ("local", "total"):
        for j in (1, 2):
            for k in ("accuracy_pct", "loss", "held_kl", "proxy"):
                check(tr[s, arm, 2, j][k], tr[s, "mean", 2, j][k])
    assert max(max(errors), diff) <= 1e-7 and checks[s,]["mismatches"]==0
    check(max(errors), checks[s,]["block_error"])
    check(diff, checks[s,]["endpoint_error"])


def boundary(s, arm, t, batch, stage, old):
    field = {"local": "max_q", "total": "total_q"}.get(arm, "mean_q")
    for r in batch:
        assert 0 < r["radius"] <= .03 and r["step"]>0 and 1 <= r["top"]<t
        assert r["mean_q"] <= r["max_q"]+1e-13 and r["total_q"] <= r["max_q"]+1e-13
        if arm in ("local", "total"):
            assert 1 <= r["active"] < t and abs(r["gap"]) <= 1e-7
            assert 0 < r["weight_max"] <= 1+1e-12 and 0 <= r["weight_l1"] <= 2
            assert abs(r["cosine"]) <= 1+1e-12
        decision = "mismatch" if abs(r["train_change"])>1e-6 else (
            "proxy" if r[field]>=0 else "accept")
        assert r["status"]==decision
    accepted = [r for r in batch if r["status"]=="accept"]
    assert stage["blocks"]==len(batch) and stage["accepted"]==len(accepted)
    row = dict(seed=s, arm=arm, after=t, accepted=len(accepted),
               length=sum(r["step"] for r in accepted),
               increase_some=sum(r["max_q"]>0 for r in accepted),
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


def main():
    ev = load("blocks", "seed arm task block", 29160)
    st = load("stages", "seed arm after", 120)
    tr = load("trajectory", "seed arm after task", 660)
    sd = load("seeds", "seed arm", 12)
    checks = load("checks", "seed", 3)
    summary = json.loads((ROOT/"summary.json").read_text())
    ref = {(r["seed"], r["block"]): r for r in read("../13/blocks") if r["arm"]=="center"}
    end = {r["seed"]: r for r in read("../13/seeds") if r["arm"]=="center"}
    scores = {(r["seed"], "base"): r for r in read("../12/seeds") if r["arm"]=="base"}
    boundaries, pairs = [], []
    assert len(ref)==810
    for s in SEEDS:
        compare_second(s, ev, tr, ref, end, checks)
        for arm in ARMS:
            row = recompute(s, arm, tr, st, ev, boundaries)
            scores[s, arm] = row
            for k, v in row.items():
                check(v, sd[s, arm][k])
            for k, name in (("base_mean","mean_damage"), ("base_worst","worst_damage"),
                            ("base_final","final_pct")):
                check(sd[s, arm][k], scores[s, "base"][name])
    for left, right in (("total","local"), ("total","base"), ("local","base"),
                        ("mean","base"), ("mean","layer"), ("total","mean")):
        name = left+"_minus_"+right
        cols = [k for k in scores[0, left] if k!="worst_task"]
        group = [dict(contrast=name, seed=s, **{
            k: scores[s, left][k]-scores[s, right][k] for k in cols}) for s in SEEDS]
        avg = {k: mean(r[k] for r in group) for k in cols}
        if name in summary:
            ref = summary[name]
            metric = "worst_damage" if left=="total" else "mean_damage"
            assert ref["metric"]==metric and len(ref["differences"])==len(group)
            for r, d in zip(group, ref["differences"]):
                check(r[metric], d)
            check(avg[metric], ref["mean"])
        pairs.extend(group+[dict(contrast=name, seed="mean", **avg)])
    save("boundaries", boundaries)
    save("pairs", pairs)
    print("verified", len(sd), len(st), len(tr), len(ev), len(boundaries), len(pairs))


if __name__ == "__main__":
    main()
