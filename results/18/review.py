"""Rebuild decisions, trajectories and restricted quadratic solutions and local branches from the published scalars. Python standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("cap", "ray", "plane", "curved", "small")
SITES = (1,68,135,203,270)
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


def certificate(r):
    """Evaluate the recorded model by elementary arithmetic, without eigensolver calls."""
    t, p, q = r["multiplier"], r["p1"], r["p2"]
    a, b, c = r["A11"], r["A12"], r["A22"]
    x, y = r["a1"], r["a2"]
    n = math.hypot(p,q)
    assert r["dim"] in (1,2) and r["scale"]>0 and r["grad_norm"]>0
    if r["dim"]==1:
        assert y==q==b==c==0.
        smallest = a
    else:
        smallest = (a+c-math.hypot(a-c,2*b))/2
    check(smallest,r["minimum"])
    gap = max(math.hypot(x+(a+t)*p+b*q,y+b*p+(c+t)*q),
              n-1., -t, -smallest-t, abs(t*(1.-n)))
    assert max(gap,r["residual"],r["orthogonal"],r["check_error"])<=1e-8
    check(gap, r["residual"])
    radius = min(.03,.01*r["grad_norm"]) if r["arm"]=="small" else .03
    check(radius,r["radius"])
    check(radius*n,r["length"])
    check(p/n,r["cosine"])
    check(radius*r["scale"]*(x*p+y*q+.5*(a*p*p+2*b*p*q+c*q*q)),r["predicted"])
    assert r["predicted"]<=1e-12 and r["step"]>0
    if r["arm"] in ("cap","ray"):
        assert r["dim"]==1
        check(r["cosine"],1.)
    if r["arm"]=="cap":
        check(a,0.)
        check(n,1.)
    if r["arm"] not in ("curved","small"):
        check(r["bend"],0.)
    return gap


def boundary(s, arm, t, batch, stage, old):
    residuals = [certificate(r) for r in batch]
    for r in batch:
        assert r["mean_q"]<=r["max_q"]+1e-13 and r["total_q"]<=r["max_q"]+1e-13
        decision = "mismatch" if abs(r["train_change"])>1e-6 else (
            "proxy" if r["mean_q"]>=0 else "accept")
        assert r["status"]==decision
    accepted = [r for r in batch if r["status"]=="accept"]
    assert stage["blocks"]==len(batch) and stage["accepted"]==len(accepted)
    row = dict(seed=s, arm=arm, after=t, accepted=len(accepted), n=len(batch),
               path=sum(r["step"] for r in accepted),
               increase_some=sum(r["max_q"]>0 for r in accepted),
               max_residual=max(residuals,default=None),
               max_orthogonal=max((r["orthogonal"] for r in batch),default=None),
               max_rebuild=max((r["check_error"] for r in batch),default=None),
               max_rounding=max((abs(r["length"]-r["step"]) for r in batch),default=None),
               max_loss_error=max((abs(r["train_change"]) for r in accepted),default=None),
               hits=sum(abs(r["length"]-r["radius"])<=1e-9 for r in batch),
               negative=sum(r["minimum"]<0 for r in batch),
               model_mae=mean(abs(r["predicted"]-r["mean_q"]) for r in batch) if batch else None,
               branch_seconds=stage["branch_seconds"])
    for k in ("cosine", "length", "predicted", "mean_q", "bend"):
        row["avg_"+k] = mean(r[k] for r in batch) if batch else None
    for k in ("proxy", "held_kl", "change"):
        row[k+"_task"] = int(max(old,key=lambda r:r[k])["task"]) if old else None
        row[k+"_avg"] = mean(r[k] for r in old) if old else None
        row[k+"_max"] = max(r[k] for r in old) if old else None
    if old:
        end = batch[-1]
        for before, delta, agg in (("before_avg","mean_q","proxy_avg"),
                                   ("before_max","total_q","proxy_max")):
            value = end[before]+(end[delta] if end["status"]=="accept" else 0.)
            check(value,row[agg],1e-8)
            row["error_"+agg] = abs(value-row[agg])
    else:
        row.update(error_proxy_avg=None,error_proxy_max=None)
    return row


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


def alternatives(ev, branches, details):
    cols = ("old_change","kl_change","current_change","mean_q","step")
    summary, contrasts = [], []
    for s in SEEDS:
        group = {}
        for arm in ARMS+("mean",):
            batch = []
            for t in range(2,11):
                for b in SITES:
                    e = branches[s,arm,t,b]
                    rows = [details[s,arm,t,b,j] for j in range(1,t)]
                    check(mean(r["loss_change"] for r in rows),e["old_change"])
                    check(mean(r["kl_change"] for r in rows),e["kl_change"])
                    assert e["status"] in ("accept","proxy")
                    ok = e["status"]=="accept"
                    assert (e["proposed_q"]<0)==ok
                    check(e["mean_q"],e["proposed_q"] if ok else 0.)
                    assert abs(e["train_change"])<=1e-6
                    if not ok:
                        assert all(abs(e[k])<=1e-8 for k in cols)
                    else:
                        assert e["step"]>0
                    if arm=="curved":
                        real = ev[s,arm,t,b]
                        assert e["status"]==real["status"]
                        check(real["mean_q"],e["proposed_q"])
                        for k in ("mean_q","step","train_change"):
                            check(real[k] if ok else 0.,e[k])
                    batch.append(e)
            group[arm] = batch
            summary.append(dict(seed=s,arm=arm,n=len(batch),
                                accepted=sum(r["status"]=="accept" for r in batch),
                                better=sum(r["old_change"]<-1e-12 for r in batch),
                                worse=sum(r["old_change"]>1e-12 for r in batch),
                                **{k:mean(r[k] for r in batch) for k in cols}))
        for left,right in (("curved","cap"),("curved","mean"),("ray","cap"),("plane","ray"),
                           ("curved","plane"),("small","mean"),("curved","small")):
            for both in (False,True):
                pairs = [(x,y) for x,y in zip(group[left],group[right])
                         if not both or x["status"]==y["status"]=="accept"]
                changes = {k:mean(x[k]-y[k] for x,y in pairs) if pairs else None for k in cols}
                contrasts.append(dict(seed=s,contrast=left+"_minus_"+right,
                                      subset="both" if both else "all", n=len(pairs),
                                      better=sum(x["old_change"]<y["old_change"]-1e-12 for x,y in pairs),
                                      worse=sum(x["old_change"]>y["old_change"]+1e-12 for x,y in pairs),
                                      **changes))
    return summary, contrasts


def main():
    ev = load("blocks", "seed arm task block", 36450)
    st = load("stages", "seed arm after", 150)
    tr = load("trajectory", "seed arm after task", 825)
    sd = load("seeds", "seed arm", 15)
    br = load("branches","seed arm task block",810)
    details = load("details","seed arm task block old_task",4050)
    results, contrasts = alternatives(ev,br,details)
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
    assert len(pairs)==60
    save("boundaries", boundaries)
    save("pairs", pairs)
    save("local", results)
    save("contrasts", contrasts)
    print("verified",len(sd),len(st),len(tr),len(ev),len(br),len(details),len(pairs))


if __name__ == "__main__":
    main()
