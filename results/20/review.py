"""Rebuild decisions, trajectories and restricted quadratic solutions and local branches from the published scalars. Python standard library only."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TRACE = {"trace2":"ray", "trace4":"plane"}
BOUNDED = ("limit4","carry4","price4")
ARMS = tuple(TRACE)+BOUNDED
CHOICES = ("plane","free4")+BOUNDED
TESTS = (("price4","carry4"), ("price4","limit4"), ("carry4","limit4"),
         ("trace2","ray"), ("trace4","plane"), ("trace2","fixed2"), ("trace4","fixed4"),
         ("price4","trace4"), ("price4","target"))
LOCAL = [(a,b) for i,a in enumerate(CHOICES) for b in CHOICES[:i]]
REF = {}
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


def vector(r, label):
    return [r[label+str(i+1)] for i in range(int(r["dim"]))]


def certificate(r):
    """The unbudgeted demand and the issued step solve two different problems."""
    eig, lin = vector(r,"eig"), vector(r,"lin")
    price, arm = r["price"], r["arm"]
    dim = 2 if arm in ("trace2","plane") else 4
    assert 1<=len(eig)<=dim and eig==sorted(eig) and eig[0]>=-1e-8
    assert r["grad_norm"]>0 and price>=0
    if arm!="price4":
        check(price,0.)
    maxgap = 0.
    for demand in (True,False):
        if demand:
            z, size, shift = vector(r,"want"),r["demand"],r["demand_shift"]
            cap, gain, saved = .03,r["demand_gain"],r["demand_residual"]
        else:
            z, size, shift = vector(r,"coord"),r["length"],r["multiplier"]
            cap, gain, saved = r["cap"],r["gain"],r["residual"]
        sphere = arm in TRACE and not demand
        ell = math.hypot(*z)
        check(ell,size)
        assert 0<cap<=.03 and ell<=cap+1e-8
        scale = max(math.hypot(*lin),ell*math.hypot(*eig),1e-12)
        triples = list(zip(eig,lin,z))
        check(-sum((b+.5*a*x)*x for a,b,x in triples),gain)
        if ell==0:
            assert not sphere and price+1e-14>=math.hypot(*lin)
            gap = 0.
        else:
            station = math.hypot(*(b+(a+shift)*x for a,b,x in triples))
            gap = max(station/scale,-(eig[0]+shift)*ell/scale,ell/.03-1.)
            if sphere:
                check(ell,cap,1e-8)
            else:
                mu = shift-price/ell
                gap = max(gap, ell/cap-1., -mu*ell/scale, abs(mu*(cap-ell))/scale)
        check(saved,gap,5e-11)
        maxgap = max(maxgap,gap,saved)
        if demand:
            assert gain-price*ell>=-1e-10
            assert gain<=r["gain"+str(dim)]+1e-8
            if price==0:
                check(gain,r["gain"+str(dim)])
                check(ell,r["radius"+str(dim)])
            continue
        check(scale,r["scale"])
        check(r["match_error"],abs(ell-cap) if sphere else 0.)
        check(ell,cap if sphere else min(cap,r["demand"]),1e-8)
        if ell:
            check(r["cosine"],-sum(x*b for x,b in zip(z,lin))/(ell*math.hypot(*lin)),1e-8)
        slope = sum((b+a*x)*x for a,b,x in triples)
        check(slope,r["slope_dot"])
        assert r["slope_norm"]+1e-10>=math.hypot(*(b+a*x for a,b,x in triples))
        check(slope+ell*r["slope_norm"],r["bound"])
    assert r["gain1"]<=r["gain2"]+1e-8
    if r["gain4"] is not None:
        assert r["gain2"]<=r["gain4"]+1e-8
    assert r["bound"]>=-1e-8
    assert max(maxgap,r["match_error"],r["orthogonal"],r["direct_error"],r["model_error"])<=1e-8
    return maxgap


def budget(r, spent):
    arm = r["arm"]
    if arm in TRACE:
        ref = REF[r["seed"],TRACE[arm],r["task"],r["block"]]
        available = min(.03,ref["length"])
    elif arm=="limit4":
        available = .01
    elif arm in ("price4","carry4"):
        available = min(.03,.01*r["block"]-spent)
    else:
        available = .03
    check(r["balance_in"],spent)
    check(r["available"],available)
    check(r["cap"],available-(1e-7 if arm in BOUNDED else 0.))


def account(arm, batch, stage):
    spent = price = rate = mismatch = prefix = actual_err = 0.
    for i,r in enumerate(batch,1):
        assert r["block"]==i
        budget(r,spent)
        check(r["prior"],spent)
        check(r["price"],price)
        if arm in TRACE:
            other = REF[r["seed"],TRACE[arm],r["task"],i]
            mismatch = max(mismatch,abs(other["length"]-r["length"]))
            actual_err = max(actual_err,abs(other["step"]-r["step"]))
        if arm=="price4":
            if i==1:
                rate = math.hypot(*vector(r,"lin"))/(.03*math.sqrt(270))
            price = max(0.,price+rate*(r["demand"]-.01))
        check(r["rate"],rate)
        check(r["next_price"],price)
        delta = max(r["length"],r["step"]) if r["status"]=="accept" else 0.
        check(r["debit"],delta)
        spent += delta
        check(spent,r["spent"])
        if arm in BOUNDED:
            assert delta<=r["available"]+1e-12
            prefix = max(prefix,spent-i*.01)
    check(spent,stage["spent"])
    assert prefix<=1e-12 and mismatch<=1e-8
    limits = dict.fromkeys(("achieved","upper","unrestricted","utility","supply_term"))
    if arm in BOUNDED and batch:
        # Summation by parts for the nonincreasing majorant of the observed prices.
        envelope = [max(x["price"] for x in batch[i:]) for i in range(len(batch))]
        rent = .01*sum(envelope)
        utility = sum(r["demand_gain"]-r["price"]*r["demand"] for r in batch)
        free = sum(r["gain4"] for r in batch)
        bound = min(utility+rent,free)
        received = sum(r["gain"] for r in batch if r["status"]=="accept")
        assert received<=bound+1e-8
        assert sum(r["price"]*r["debit"] for r in batch)<=rent+1e-10
        limits.update(achieved=received,upper=bound,unrestricted=free,utility=utility,supply_term=rent)
    for k,v in limits.items():
        if v is None:
            assert stage[k] is None
        else:
            check(v,stage[k])
    return dict(spent=spent, peak_overdraft=prefix, trace_length_error=mismatch,
                trace_actual_error=actual_err, zero=sum(r["status"]=="zero" for r in batch),
                actual_gain=-sum(r["mean_q"] for r in batch if r["status"]=="accept"), **limits)


def boundary(s, arm, t, batch, stage, old):
    residuals = [certificate(r) for r in batch]
    for r in batch:
        assert r["mean_q"]<=r["max_q"]+1e-13 and r["total_q"]<=r["max_q"]+1e-13
        decision = "mismatch" if abs(r["train_change"])>1e-6 else (
            "proxy" if r["mean_q"]>=0 else "accept")
        if r["length"]==0:
            assert r["step"]==r["train_change"]==r["mean_q"]==0
            decision = "zero"
        elif arm in BOUNDED and max(r["step"],r["length"])>r["available"]:
            decision = "budget"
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
               model_mae=mean(abs(r["gain"]+r["mean_q"]) for r in batch) if batch else None,
               seconds=stage["seconds"], branch_seconds=stage["branch_seconds"])
    row.update(account(arm,batch,stage))
    row["avg_cosine"] = mean(r["cosine"] for r in accepted) if accepted else None
    for k in ("price","demand","length", "gain", "mean_q", "bound", "radius1", "radius2", "gain1", "gain2"):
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
                    reference = ev[s,"price4",t,b]
                    budget(e,reference["prior"])
                    assert e["status"] in ("accept","zero")
                    if arm=="price4":
                        check(e["price"],reference["price"])
                        for k in ("cap","demand","length","gain","demand_gain","multiplier"):
                            check(e[k],reference[k])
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
                    if arm=="price4":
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
    br = load("branches","seed arm task block",675)
    details = load("details","seed arm task block old_task",3375)
    for r in read("../18/blocks"):
        if r["arm"] in TRACE.values():
            key = r["seed"],r["arm"],r["task"],r["block"]
            assert key not in REF and r["status"]=="accept"
            REF[key] = r
    assert len(REF)==14580
    results, contrasts = alternatives(ev,br,details)
    summary = json.loads((ROOT/"summary.json").read_text())
    scores = {(r["seed"], arm): r for arm, study in (("fixed2","19"),("fixed4","19"),("target","19"),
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
    expected |= {(a,r) for a in BOUNDED for r in ("plane","free4")}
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
    assert len(pairs)==100
    save("boundaries", boundaries)
    save("pairs", pairs)
    save("local", results)
    save("contrasts", contrasts)
    print("verified",len(sd),len(st),len(tr),len(ev),len(br),len(details),len(pairs))


if __name__ == "__main__":
    main()
