"""Rebuild decisions, trajectories and restricted quadratic solutions and local branches from the published scalars. Python standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("fixed2", "fixed4", "target", "free4")
CHOICES = ("ray","fixed2","plane","fixed4","target","free4")
TESTS = (("target","plane"),("fixed2","ray"),("fixed4","plane"),("free4","fixed4"),
         ("plane","fixed2"),("free4","plane"),("target","fixed4"))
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
    """Recompute local guarantees in eigen-coordinates, independently of the solver."""
    arm, lam, dim = r["arm"], r["multiplier"], int(r["dim"])
    k = {"ray":1,"plane":2,"fixed2":2}.get(arm,4)
    assert arm in CHOICES and 1<=dim<=k and r["grad_norm"]>0
    eig, lin, z = [[r[p+str(i)] for i in range(1,dim+1)] for p in ("eig","lin","coord")]
    assert eig==sorted(eig) and eig[0]>=-1e-8
    ell = math.hypot(*z)
    check(ell, r["length"])
    assert 0<ell<=.03+1e-10
    scale = max(math.hypot(*lin), ell*math.hypot(*eig), 1e-12)
    check(scale, r["scale"])
    triples = list(zip(eig,lin,z))
    station = math.hypot(*(b+(a+lam)*x for a,b,x in triples))/scale
    gap = max(station,-(eig[0]+lam)*ell/scale,ell/.03-1.)
    gain = -sum((b+.5*a*x)*x for a,b,x in triples)
    check(gain, r["gain"])
    check(-sum(b*x for b,x in zip(lin,z))/(ell*math.hypot(*lin)), r["cosine"],1e-8)
    assert 0<r["gain1"]<=r["gain2"]+1e-8
    if r["gain4"] is not None:
        assert r["gain2"]<=r["gain4"]+1e-8
    for j in (1,2,4):
        if r["radius"+str(j)] is not None:
            assert 0<r["radius"+str(j)]<=.03+1e-10
    mismatch = 0.
    if arm in ("fixed2","fixed4"):
        lower = str(k//2)
        mismatch = abs(ell-r["radius"+lower])
        assert gain>=r["gain"+lower]-1e-8
    else:
        gap = max(gap,-lam*ell/scale)
        if arm=="target":
            mismatch = abs(gain-r["gain2"])
            assert ell<=r["radius2"]+1e-8 and lam>0
        else:
            gap = max(gap,abs(lam*(.03-ell))/scale)
            check(ell,r["radius"+str(k)])
            check(gain,r["gain"+str(k)])
    check(gap, r["residual"])
    check(mismatch, r["match_error"])
    assert max(gap,mismatch,r["residual"],r["orthogonal"],r["model_error"],r["direct_error"])<=1e-8
    dot = sum((b+a*x)*x for a,b,x in triples)
    check(dot, r["slope_dot"])
    assert r["slope_norm"]+1e-10>=math.hypot(*(b+a*x for a,b,x in triples))
    check(dot+ell*r["slope_norm"],r["bound"])
    assert r["bound"]>=-1e-8 and r["step"]>0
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
               max_rebuild=max((max(r["model_error"],r["direct_error"]) for r in batch),default=None),
               max_rounding=max((abs(r["length"]-r["step"]) for r in batch),default=None),
               max_loss_error=max((abs(r["train_change"]) for r in accepted),default=None),
               hits=sum(abs(r["length"]-.03)<=1e-9 for r in batch),
               negative=sum(r["multiplier"]<0 for r in batch),
               model_mae=mean(abs(r["gain"]-r["mean_q"]) for r in batch) if batch else None,
               seconds=stage["seconds"], branch_seconds=stage["branch_seconds"])
    for k in ("cosine", "length", "gain", "mean_q", "bound", "radius1", "radius2", "gain1", "gain2"):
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
    cols = ("old_change","kl_change","current_change","mean_q","step","length","gain","bound","train_change")
    summary, contrasts = [], []
    for s in SEEDS:
        group = {}
        for arm in CHOICES:
            batch = []
            for t in range(2,11):
                for b in SITES:
                    e = branches[s,arm,t,b]
                    rows = [details[s,arm,t,b,j] for j in range(1,t)]
                    check(mean(r["loss_change"] for r in rows),e["old_change"])
                    check(mean(r["kl_change"] for r in rows),e["kl_change"])
                    certificate(e)
                    base = branches[s,"plane",t,b]
                    for j in (1,2,4):
                        for stem in ("gain","radius"):
                            check(e[stem+str(j)], base[stem+str(j)])
                    for k in ("grad_norm","before_avg","before_max"):
                        check(e[k],base[k])
                    assert e["status"]=="accept"
                    check(e["proposed_change"],e["train_change"])
                    check(e["proposed_step"],e["step"])
                    ok = e["status"]=="accept"
                    assert (e["proposed_q"]<0)==ok
                    check(e["mean_q"],e["proposed_q"] if ok else 0.)
                    assert abs(e["train_change"])<=1e-6
                    if not ok:
                        assert all(abs(e[k])<=1e-8 for k in cols)
                    else:
                        assert e["step"]>0
                    if arm=="target":
                        real = ev[s,arm,t,b]
                        assert e["status"]==real["status"]
                        check(real["mean_q"],e["proposed_q"])
                        for k in cols[3:]:
                            check(real[k] if ok else 0.,e[k])
                    batch.append(e)
            group[arm] = batch
            summary.append(dict(seed=s,arm=arm,n=len(batch),
                                accepted=sum(r["status"]=="accept" for r in batch),
                                better=sum(r["old_change"]<-1e-12 for r in batch),
                                worse=sum(r["old_change"]>1e-12 for r in batch),
                                **{k:mean(r[k] for r in batch) for k in cols}))
        for left,right in TESTS:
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
    ev = load("blocks", "seed arm task block", 29160)
    st = load("stages", "seed arm after", 120)
    tr = load("trajectory", "seed arm after task", 660)
    sd = load("seeds", "seed arm", 12)
    br = load("branches","seed arm task block",810)
    details = load("details","seed arm task block old_task",4050)
    results, contrasts = alternatives(ev,br,details)
    summary = json.loads((ROOT/"summary.json").read_text())
    scores = {(r["seed"], arm): r for arm, study in (("ray","18"),("plane","18"),("base","12"), ("mean","14"))
              for r in read("../"+study+"/seeds") if r["arm"]==arm}
    boundaries, pairs = [], []
    for s in SEEDS:
        for arm in ARMS:
            row = recompute(s, arm, tr, st, ev, boundaries)
            scores[s,arm] = row
            for k, value in row.items():
                check(value, sd[s,arm][k])
    expected = set(TESTS) | {(a,r) for a in ARMS for r in ("mean","base")}
    assert set(summary)=={a+"_minus_"+r for a,r in expected}
    for name, ref in summary.items():
        left, right = name.split("_minus_")
        cols = [k for k in scores[0,left] if k not in ("worst_task","seed","arm")]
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
