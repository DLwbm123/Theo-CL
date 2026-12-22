"""Rebuild decisions, trajectories and restricted quadratic solutions and local branches from the published scalars. Python standard library only."""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("norm2","metric2","norm4","match4","metric4")
METRIC = ("metric2","metric4")
CHOICES = ("plane","free4")+ARMS
TESTS = (("metric4","norm4"),("metric4","match4"),("metric2","norm2"),
         ("metric4","metric2"),("norm4","norm2"),("metric4","price4"),
         ("metric4","free4"),("norm4","free4"),("metric2","trace2"),("norm2","trace2"),
         ("metric4","trace4"),("norm4","trace4"))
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


def vector(r,label):
    return [r[label+str(i+1)] for i in range(int(r["dim"]))]


def certificate(r):
    """Recover three different KKT systems, the retraction and the write decision."""
    a,b,sig = [vector(r,key) for key in ("recent","lin","eig")]
    arm = r["arm"]
    k = 2 if arm in ("norm2","metric2","plane") else 4
    assert len(sig)<=k and sig==sorted(sig) and sig[0]>0
    assert r["move_norm"]>0 and r["entry"]>0 and r["start_cost"]>=-1e-8
    assert 0<r["quota"]<=r["entry"]+1e-8 and r["grad_norm"]>0
    assert r["gain1"]<=r["gain2"]+1e-8
    if r["gain4"] is not None:
        assert r["gain2"]<=r["gain4"]+1e-8
    cap = r["local_norm"] if arm in ("norm2","norm4") else (
        r["joint_norm"] if arm=="match4" else .03)
    check(cap,r["cap"])
    worst = 0.
    for name in ("local","joint","coord"):
        z = vector(r,name)
        ell = math.hypot(*z)
        val = .5*sum(v*x*x for v,x in zip(sig,z))
        linear = a if name=="local" else b
        gain = -sum(x*y for x,y in zip(z,linear))-val
        radius = cap if name=="coord" else .03
        if name=="coord":
            shift,t,err = r["multiplier"],r["factor"],r["residual"]
            size,energy,achieved = r["length"],r["energy"],r["gain"]
        else:
            shift,err = r[name+"_shift"],r[name+"_error"]
            t = 1. if name=="local" else r["joint_factor"]
            size,achieved = r[name+"_norm"],r[name+"_gain"]
            energy = r["quota"] if name=="local" else r["joint_energy"]
        check(ell,size)
        check(gain,achieved)
        check(val,energy)
        assert ell>0 and gain>0 and 0<t<=1.+1e-8
        scale = max(t*math.hypot(*linear),ell*math.hypot(*sig),1e-12)
        station = math.hypot(*(t*y+(v+shift)*x for y,v,x in zip(linear,sig,z)))
        gap = max(station/scale,ell/radius-1.,-shift*ell/scale,abs(shift*(radius-ell))/scale,t-1.)
        if name=="joint" or (name=="coord" and arm in METRIC):
            gap = max(gap,val/r["quota"]-1.,abs((1.-t)*(r["quota"]-val))/r["quota"])
        else:
            check(t,1.)
        check(gap,err,1e-10)
        worst = max(worst,gap,err)
        if name=="local":
            check(gain,val+shift*ell**2)
            assert 2.*val+shift*ell**2<=2.*math.sqrt(r["entry"]*val)+1e-8
        elif name=="coord":
            check(scale,r["scale"])
            assert gain<=r["gain"+str(k)]+1e-8
            if arm in METRIC:
                for x,y in zip(z,vector(r,"joint")):
                    check(x,y)
            if arm=="match4":
                check(ell,r["joint_norm"],1e-8)
                check(abs(ell-r["joint_norm"]),r["match_error"])
                assert gain>=r["joint_gain"]-1e-8
            if arm in ("plane","free4"):
                check(ell,r["radius"+str(k)])
                check(gain,r["gain"+str(k)])
            check(-sum(x*y for x,y in zip(z,b))/(ell*math.hypot(*b)),r["cosine"],1e-8)
            dot = sum(x*(y+v*x) for v,x,y in zip(sig,z,b))
            check(dot,r["slope_dot"])
            assert math.hypot(*(y+v*x for v,x,y in zip(sig,z,b)))<=r["slope_norm"]+1e-10
            check(dot+ell*r["slope_norm"],r["bound"])
            assert r["bound"]>=-1e-8
    assert max(worst,r["orthogonal"],r["model_error"],r["direct_error"],r["match_error"])<=1e-8
    c = r["angle_cos"]
    assert -1.<=c<=1.
    sine = math.sqrt(1.-c*c)
    check(r["vv"]*ell**2,r["energy"])
    cost = c*c*r["uu"]+sine*sine*r["vv"]+c*sine*r["uv"]
    assert cost>=-1e-10
    arc = min(ell,math.sqrt(r["quota"]/max(cost,1e-30))) if arm in METRIC else ell
    check(arc,r["arc_length"])
    check(cost*arc**2,r["arc_energy"])
    check(r["written_energy"],r["arc_energy"],1e-8)
    assert r["written_energy"]>=0 and r["step"]>0
    assert abs(r["increment_change"]-r["written_energy"])<=2.*math.sqrt(
        r["entry"]*r["written_energy"])+1e-10
    assert r["mean_q"]<=r["max_q"]+1e-12 and r["total_q"]<=r["max_q"]+1e-12
    assert r["step"]<=ell+1e-7
    if arm in METRIC:
        assert r["written_energy"]<=r["quota"]+1e-10
    assert abs(r["train_change"])<=1e-6 and r["mean_q"]<0 and r["status"]=="accept"
    return worst


def boundary(s, arm, t, batch, stage, old, start_value):
    residuals = [certificate(r) for r in batch]

    # The new anchor contributes zero and the new average includes it.
    expected = start_value*(t-2)/(t-1) if t>1 else 0.
    gaps = []
    for r in batch:
        gaps.append(abs(expected-r["start_cost"]))
        check(r["start_cost"],expected,1e-8)
        expected = r["before_avg"]+r["mean_q"]
    accepted = [r for r in batch if r["status"]=="accept"]
    assert stage["blocks"]==len(batch) and stage["accepted"]==len(accepted)
    row = dict(seed=s, arm=arm, after=t, accepted=len(accepted), n=len(batch),
               path=sum(r["step"] for r in accepted),
               increase_some=sum(r["max_q"]>0 for r in accepted),
               max_residual=max(residuals,default=None),
               max_orthogonal=max((r["orthogonal"] for r in batch),default=None),
               max_rebuild=max((max(r["model_error"],r["direct_error"]) for r in batch),default=None),
               max_rounding=max((abs(r["arc_length"]-r["step"]) for r in batch),default=None),
               max_loss_error=max((abs(r["train_change"]) for r in accepted),default=None),
               hits=sum(abs(r["length"]-.03)<=1e-9 for r in batch),
               negative=sum(r["multiplier"]<0 for r in batch),
               model_mae=mean(abs(r["gain"]+r["mean_q"]) for r in batch) if batch else None,
               seconds=stage["seconds"], branch_seconds=stage["branch_seconds"])
    row.update(chain_error=max(gaps,default=None),
               active=sum(r["factor"]<1. for r in batch),
               shortened=sum(r["length"]-r["arc_length"]>1e-10 for r in batch),
               block_worse=sum(r["increment_change"]>0. for r in accepted),
               energy_used=sum(r["written_energy"] for r in accepted),
               quota_sum=sum(r["quota"] for r in batch),
               energy_rounding=max((abs(r["arc_energy"]-r["written_energy"]) for r in batch),default=None))
    row["avg_cosine"] = mean(r["cosine"] for r in accepted) if accepted else None
    for k in ("entry","quota","energy","written_energy","increment_change","length", "gain", "mean_q", "bound", "radius1", "radius2", "gain1", "gain2"):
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
        previous = boundaries[-1]["proxy_avg"] if t>2 else 0.
        boundaries.append(boundary(s, arm, t, batch, st[s, arm, t], old, previous))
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
    cols = ("old_change","kl_change","current_change","mean_q","step","length","gain","bound","train_change",
            "entry","quota","energy","written_energy","increment_change","arc_length")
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
                    for k in ("grad_norm","before_avg","before_max","start_cost","entry","move_norm","uu"):
                        check(e[k],base[k])
                    other = branches[s,"metric2" if arm in ("plane","norm2","metric2") else "metric4",t,b]
                    for k in ("local_norm","local_gain","joint_gain","quota","joint_norm"):
                        check(e[k],other[k])
                    if arm=="match4":
                        check(e["length"],other["length"],1e-8)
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
                    if arm=="metric4":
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
        for left,right in LOCAL:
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
    br = load("branches","seed arm task block",945)
    details = load("details","seed arm task block old_task",4725)
    results, contrasts = alternatives(ev,br,details)
    summary = json.loads((ROOT/"summary.json").read_text())
    scores = {(r["seed"], arm): r for arm, study in (("trace2","20"),("trace4","20"),("price4","20"),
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
