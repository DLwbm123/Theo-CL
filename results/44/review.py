"""Compute scope, numerical evidence and learning evidence separately."""
from collections import Counter
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent


def load(name, directory=ROOT):
    with (directory/f"{name}.csv").open() as f:
        return [{k:v if k=="arm" or k.endswith("code") else float(v) for k,v in r.items()}
                for r in csv.DictReader(f)]


def save(name,rows):
    with (ROOT/f"{name}.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def eq(a,b):
    assert isclose(a,b,abs_tol=1e-10), (a,b)


def key(p):
    return tuple(p[k] for k in ("seed","task","epoch"))


def main():
    seeds,stages,updates,checks,hist,probes,details = [
        load(k) for k in ("seeds","stages","updates","checks","history","probes","details")]
    assert [len(t) for t in (seeds,stages,updates,checks,hist,probes,details)]==[3,15,96,15,12,96,336]
    assert all(isfinite(x) for t in (seeds,stages,updates,checks,hist,probes,details)
               for r in t for x in r.values() if isinstance(x,float))
    assert all(r["history_bytes"]<=42029128 and r["slope_bytes"]==1260288 for r in hist)
    assert all(r["epochs"]==(16 if r["after"]==1 else 8) for r in stages)
    assert [key(p) for p in probes]==[(i,t,e) for i in (48,49,50) for t in range(2,6)
                                    for e in range(1,9)]
    for u,p in zip(updates,probes,strict=True):
        assert key(u)==key(p) and u["reference"]==p["D_accepted"]
        assert p["full_rate"]+1.e-6*p["norm_h"]>=p["restricted_rate"]
        assert p["slope_error"]<=1.e-6
        if u["reference"]:
            assert u["q_final"]<0 and u["robust"]<0 and u["length"]<=.0300001
            assert max(abs(u["first"]),u["second"])<=1e-6 and u["kkt"]<=1e-5
        group = [r for r in details if key(r)==key(p)]
        assert [r["measured"] for r in group]==list(range(1,int(p["task"])+1))
        for a in "DE":
            for k,suffix in (("ce",""),("pct","_pp")):
                v = [r[a+"_"+k]-r["start_"+k] for r in group]
                eq(mean(v[:-1]),p[a+"_old"+suffix])
                eq(v[-1],p[a+"_new"+suffix])
                if k=="ce":
                    eq(max(v[:-1]),p[a+"_worst"])
                if not p[a+"_accepted"]:
                    assert all(x==0. for x in v)
    narrower = [p for p in probes if p["E_code"]=="stationary"]
    recovered = [p for p in narrower if p["D_accepted"] and p["expanded"] and
                 p["full_rate"]>1.e-6*p["norm_h"]]
    ok = (len(narrower)>=6 and len({p["seed"] for p in narrower})>=2 and
          len(recovered)>=.8*len(narrower))
    metrics = []
    for label,group in (("all",probes),("stationary",narrower),("recovered",recovered),
                        ("other",[p for p in probes if p["E_code"]!="stationary"])):
        if not group:
            continue
        diff = {k:mean(p["D_"+k]-p["E_"+k] for p in group)
                for k in ("old","worst","old_pp","new","new_pp","length","q")}
        metrics.append(dict(group=label,n=len(group),accepted=sum(p["D_accepted"] for p in group),
                            expanded=sum(p["expanded"] for p in group),
                            worst_up=sum(p["D_worst"]>0 for p in group),
                            old_down=sum(p["D_old"]<0 for p in group),
                            all_nonincreasing=sum(max(p["D_worst"],p["D_new"])<=0 for p in group),
                            max_error=max(p["slope_error"] for p in group),
                            max_gap=max(p["D_gap"] for p in group),
                            full_ratio=median(p["full_rate"]/p["norm_h"] for p in group),
                            restricted_ratio=median(p["restricted_rate"]/p["norm_h"] for p in group),
                            **diff))
    save("mechanism",metrics)
    ref = ROOT.parent/"43"
    ref_checks = load("checks",ref)
    index = {(int(s["seed"]),s["arm"]):s for s in load("seeds",ref)+seeds}
    pairs = []
    for i in (48,49,50):
        s = index[i,"D"]
        cs = [r for r in checks if r["seed"]==i]
        assert [r["task"] for r in cs]==[1,2,3,4,5]
        eq(s["final_pct"],mean(r["final_pct"] for r in cs))
        eq(s["acquired_pct"],mean(r["acquired_pct"] for r in cs))
        eq(s["gain_pp"],mean(r["acquired_pct"]-r["before_pct"] for r in cs))
        eq(s["damage_ce"],mean(r["final_ce"]-r["acquired_ce"] for r in cs[:-1]))
        eq(s["final_pct"],s["acquired_pct"]+.8*s["bwt_pp"])
        for r in ref_checks:
            if r["seed"]==i and r["task"]==1:
                eq(cs[0]["acquired_ce"],r["acquired_ce"])
        pairs.append(dict(seed=i,stops=sum(p["seed"]==i for p in narrower),
                          restored=sum(p["seed"]==i for p in recovered),
                          **{a+"_"+k:s[k]-index[i,a][k] for a in "EPC" for k in
                             ("final_pct","acquired_pct","bwt_pp","gain_pp","damage_ce")}))
    save("pairs",pairs)
    delta = {a:[r[a+"_final_pct"] for r in pairs] for a in "EPC"}
    stable = (mean(delta["E"])>1e-10 and sum(x>1e-10 for x in delta["E"])>=2
              and all(mean(delta[a])>=-1e-10 and sum(x>=-1e-10 for x in delta[a])>=2 for a in "CP"))
    summary = []
    for a in "DEPC":
        ss = [index[i,a] for i in (48,49,50)]
        avg = {k:mean(s[k] for s in ss) for k in ss[0] if k not in ("seed","arm")}
        summary.append(dict(arm=a,**avg,seconds=avg["fit_seconds"]+avg["memory_seconds"],
                            peak_mib=avg["peak_bytes"]/2**20))
    save("summary",summary)
    print("same states",Counter((p["D_code"],p["E_code"]) for p in probes))
    print("direction",ok,"restored",len(recovered),"of",len(narrower))
    print("accuracy",stable,{a:round(mean(v),4) for a,v in delta.items()})


if __name__=="__main__":
    main()
