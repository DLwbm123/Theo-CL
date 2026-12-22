"""Rebuild decisions, trajectories and restricted quadratic solutions and local branches from the published scalars. Python standard library only."""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("gate2","extra2","cone2","equal2","joint2","joint4")
EXPAND = ("extra2","equal2","joint2","joint4")
GUARD = ("cone2","joint2","joint4")
CHOICES = ("plane","free4")+ARMS
TESTS = (("joint2","gate2"),("joint2","extra2"),("joint2","cone2"),("joint2","equal2"),
         ("cone2","gate2"),("joint4","joint2"),("joint4","free4"),
         ("joint2","metric4"),("joint4","metric4"))
LOCAL = [(a,b) for i,a in enumerate(CHOICES) for b in CHOICES[:i]]
SITES = (1,68,135,203,270)
SEEDS = range(3)


def read(stem):
    path = ROOT/(stem+".csv")
    with (path.open() if path.exists() else gzip.open(str(path)+".gz","rt")) as f:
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


def vector(row,key):
    return [row[key+str(i+1)] for i in range(int(row["dim"]))]


def proposed(r):
    """Restore the proposal for the scalar checks that precede acceptance."""
    if "proposed_q" not in r:
        return r
    return dict(r,mean_q=r["proposed_q"],train_change=r["proposed_change"],
                step=r["proposed_step"],other_change=r["proposed_other"])


def certificate(row):
    r = proposed(row)
    a = r["arm"]
    eig,b,c = [vector(r,k) for k in ("eig","lin","side")]
    dim = 4 if a in ("joint4","free4") else 2
    assert len(eig)==dim+int(a in EXPAND)
    assert eig==sorted(eig) and eig[0]>=-1e-8 and math.hypot(*c)<=1.+1e-8
    assert r["grad_norm"]>0 and r["perp"]>0
    if a in EXPAND:
        check(math.hypot(*c),1.,1e-8)
    else:
        check(r["nested_gain"],r["raw_gain"])
        check(r["nested_length"],r["raw_length"])
    assert r["nested_gain"]<=r["raw_gain"]+1e-8 and 0<r["gain"]<=r["raw_gain"]+1e-8
    gaps = []
    for raw in (True,False):
        z = vector(r,"raw" if raw else "coord")
        lam = r["raw_shift"] if raw else r["multiplier"]
        mu = 0. if raw else r["dual"]
        ell = math.hypot(*z)
        assert 0<ell<=.03+1e-8
        scale = max(math.hypot(*b),ell*math.hypot(*eig),1e-12)
        gain = -sum(x*(y+.5*s*x) for x,y,s in zip(z,b,eig))
        slope = sum(x*y for x,y in zip(c,z))
        prefix = "raw_" if raw else ""
        check(ell,r[prefix+"length"])
        check(slope,r[prefix+"slope"])
        check(gain,r[prefix+"gain"])
        station = math.hypot(*(v+(s+lam)*x+mu*y for v,s,x,y in zip(b,eig,z,c)))
        gap = max(station/scale,ell/.03-1.,-lam*ell/scale,
                  abs(lam*(.03-ell))/scale,-(eig[0]+lam)*ell/scale)
        if not raw:
            check(scale,r["scale"])
            if a=="equal2":
                gap = max(gap,abs(slope)/.03)
            elif a in GUARD:
                gap = max(gap,slope/.03,-mu/scale,abs(mu*slope)/(.03*scale))
            else:
                check(mu,0.)
        saved = r["raw_error"] if raw else r["residual"]
        check(gap,saved,1e-10)
        gaps.extend([saved,gap])
    assert r["active"]==int(a=="equal2" or (a in GUARD and r["raw_slope"]>0))
    if not r["active"]:
        check(r["gain"],r["raw_gain"])
        check(r["length"],r["raw_length"])
        check(r["dual"],0.)
    assert max(gaps+[r["orthogonal"],r["tangent_error"],r["model_error"],r["direct_error"]])<=1e-8
    # This run reached a finite candidate for every planned decision.
    assert r["joint"]==int(a=="equal2" or (a in GUARD and r["pre_second"]>1e-6))
    step,h,k = r["step"],r["first_coord"],r["second_coord"]
    assert abs(r["pre_first"])<=1e-6 and step>0 and abs(r["cosine"])<=1.+1e-8
    check(step,ell,1e-7)
    if not r["joint"]:
        check(r["train_change"],r["pre_first"])
        check(r["other_change"],r["pre_second"])
        check(k,-slope*math.sqrt(max(0.,1.-(h/step)**2)),1e-7)
    # Both retractions preserve the direction orthogonal to the two normals.
    side = math.sqrt(max(0.,step**2-h**2-k**2))
    expected = (-slope*k+math.sqrt(max(0.,ell**2-slope**2))*side)/ell
    check(step*r["cosine"],expected,1e-7)
    assert r["mean_q"]<=r["max_q"]+1e-12 and r["total_q"]<=r["max_q"]+1e-12
    da,db = r["train_change"],r["other_change"]
    if abs(da)>1e-6:
        decision = "mismatch"
    elif (a=="equal2" and abs(db)>1e-6) or ((a in GUARD or a=="gate2") and db>1e-6):
        decision = "other"
    else:
        decision = "proxy" if r["mean_q"]>=0 else "accept"
    assert r["status"]==decision
    return max(gaps)


def boundary(s, arm, t, batch, stage, old):
    residuals = [certificate(r) for r in batch]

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
               model_mae=mean(abs(r["gain"]+r["mean_q"]) for r in batch) if batch else None,
               seconds=stage["seconds"], branch_seconds=stage["branch_seconds"])
    row.update(proposed_path=sum(r["step"] for r in batch),
               active=sum(r["active"] for r in batch),joint=sum(r["joint"] for r in batch),
               negative_dual=sum(r["dual"]<0 for r in batch),
               reject_other=sum(r["status"]=="other" for r in batch),
               reject_proxy=sum(r["status"]=="proxy" for r in batch),
               reject_mismatch=sum(r["status"]=="mismatch" for r in batch),
               max_other=max((r["other_change"] for r in accepted),default=None))
    for k in ("length","gain","raw_gain","train_change","other_change","mean_q","step"):
        row["avg_"+k] = mean(r[k] for r in batch) if batch else None
        row["applied_"+k] = sum(r[k] for r in accepted)/len(batch) if batch else None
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




def alternatives(ev,branches,details):
    summary, contrasts = [], []
    cols = ("length","step","gain","applied_gain","mean_q","train_change","other_change",
            "old_change","kl_change","current_change","proposed_q","proposed_other")
    for s in SEEDS:
        groups = {arm:[] for arm in CHOICES}
        for t in range(2,11):
            for b in SITES:
                base = branches[s,"plane",t,b]
                for arm in CHOICES:
                    r = branches[s,arm,t,b]
                    certificate(r)
                    refs = [details[s,arm,t,b,j] for j in range(1,t)]
                    for k in ("grad_norm","parallel","perp","before_avg","before_max","train_loss","other_loss"):
                        check(r[k],base[k])
                    nested = branches[s,"free4" if arm in ("free4","joint4") else "plane",t,b]
                    check(r["nested_gain"],nested["gain"])
                    check(r["nested_length"],nested["length"])
                    if arm in ("extra2","joint2","equal2"):
                        extra = branches[s,"extra2",t,b]
                        check(r["raw_gain"],extra["gain"])
                        check(r["raw_length"],extra["length"])
                    if arm=="gate2":
                        for k in ("proposed_step","proposed_q","proposed_change","proposed_other"):
                            check(r[k],base[k])
                    check(mean(x["loss_change"] for x in refs),r["old_change"])
                    check(mean(x["kl_change"] for x in refs),r["kl_change"])
                    ok = r["status"]=="accept"
                    for k,j in (("mean_q","proposed_q"),("step","proposed_step"),
                                ("train_change","proposed_change"),("other_change","proposed_other")):
                        check(r[k],r[j] if ok else 0.)
                    if not ok:
                        assert max(abs(r[k]) for k in ("old_change","kl_change","current_change"))<=1e-8
                    if arm=="joint2":
                        original = ev[s,arm,t,b]
                        restored = proposed(r)
                        for k,x in original.items():
                            if isinstance(x,float):
                                check(x,restored[k])
                            else:
                                assert x==restored[k]
                    groups[arm].append(dict(r,applied_gain=r["gain"] if ok else 0.))
        for section in ("all","first","later"):
            picked = {a:[x for x in batch if section=="all" or (x["block"]==1)==(section=="first")]
                      for a,batch in groups.items()}
            for arm,batch in picked.items():
                summary.append(dict(seed=s,arm=arm,section=section,n=len(batch),
                                    accepted=sum(r["status"]=="accept" for r in batch),
                                    old_better=sum(r["old_change"]<-1e-12 for r in batch),
                                    new_better=sum(r["current_change"]<-1e-12 for r in batch),
                                    **{k:mean(x[k] for x in batch) for k in cols}))
            for left,right in LOCAL:
                for both in (False,True):
                    pairs = [(x,y) for x,y in zip(picked[left],picked[right],strict=True)
                             if not both or x["status"]==y["status"]=="accept"]
                    changes = {k:mean(x[k]-y[k] for x,y in pairs) if pairs else None for k in cols}
                    contrasts.append(dict(seed=s,contrast=left+"_minus_"+right,section=section,
                                          subset="both" if both else "all",n=len(pairs),
                                          old_better=sum(x["old_change"]<y["old_change"]-1e-12 for x,y in pairs),
                                          new_better=sum(x["current_change"]<y["current_change"]-1e-12 for x,y in pairs),
                                          **changes))
    return summary,contrasts


def main():
    ev = load("blocks", "seed arm task block", 43740)
    st = load("stages", "seed arm after", 180)
    tr = load("trajectory", "seed arm after task", 990)
    sd = load("seeds", "seed arm", 18)
    br = load("branches","seed arm task block",1080)
    details = load("details","seed arm task block old_task",5400)
    results, contrasts = alternatives(ev,br,details)
    summary = json.loads((ROOT/"summary.json").read_text())
    scores = {(r["seed"], arm): r for arm, study in (("metric4","21"),
                                                        ("free4","19"),("ray","18"),("plane","18"),("base","12"), ("mean","14"))
              for r in read("../"+study+"/seeds") if r["arm"]==arm}
    boundaries, pairs = [], []
    for s in SEEDS:
        for arm in ARMS:
            row = recompute(s, arm, tr, st, ev, boundaries)
            scores[s,arm] = row
            for k, value in row.items():
                check(value, sd[s,arm][k])
    expected = set(TESTS) | {(a,r) for a in ARMS for r in ("mean","base")}
    expected |= {(a,"plane") for a in ARMS}
    assert set(summary)=={a+"_minus_"+r for a,r in expected}
    for name, ref in summary.items():
        left, right = name.split("_minus_")
        cols = [k for k in scores[0,left] if k!="worst_task"]
        group = [dict(contrast=name, seed=s, **{
            k: scores[s,left][k]-scores[s,right][k] for k in cols}) for s in SEEDS]
        avg = {k: mean(r[k] for r in group) for k in cols}
        for k in ("mean_damage", "worst_damage", "final_pct", "acquired_pct","old_loss"):
            for r, value in zip(group, ref[k]["differences"], strict=True):
                check(r[k], value)
            check(avg[k], ref[k]["mean"])
        pairs.extend(group+[dict(contrast=name, seed="mean", **avg)])
    assert len(pairs)==108
    save("boundaries", boundaries)
    save("pairs", pairs)
    save("local", results)
    save("contrasts", contrasts)
    print("verified",len(sd),len(st),len(tr),len(ev),len(br),len(details),len(pairs))


if __name__ == "__main__":
    main()
