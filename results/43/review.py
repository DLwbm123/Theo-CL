"""Recompute the screen using only published scalar CSVs."""
import csv
from collections import Counter
from math import isclose,isfinite
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent


def table(name,root=ROOT):
    def number(k,v):
        return v if k in ("arm","code","E_code","P_code") else float(v)
    with (root/(name+".csv")).open() as f:
        return [{k:number(k,v) for k,v in row.items()} for row in csv.DictReader(f)]


def save(name,rows,root=ROOT):
    with (root/(name+".csv")).open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def eq(a,b):
    assert isclose(a,b,abs_tol=1e-10), (a,b)


def main():
    seeds,stages,actions,hist,checks,probes,details = [
        table(k) for k in ("seeds","stages","updates","history","checks","probes","details")]
    assert [len(t) for t in (seeds,stages,actions,hist,checks,probes,details)]==[9,45,288,36,45,27,108]
    assert all(isfinite(x) for t in (seeds,stages,actions,hist,checks,probes,details)
               for r in t for x in r.values() if isinstance(x,float))
    index = {}
    for s in seeds:
        i,a = int(s["seed"]),s["arm"]
        index[i,a] = s
        def get(t):
            return [r for r in t if (r["seed"],r["arm"])==(i,a)]
        cs,up,st,hh = map(get,(checks,actions,stages,hist))
        assert [r["task"] for r in cs]==[1,2,3,4,5]
        assert [r["epochs"] for r in st]==[16,8,8,8,8]
        assert [(r["task"],r["epoch"]) for r in up]==[(k,e) for k in range(2,6) for e in range(1,9)]
        assert [r["after"] for r in hh]==[1,2,3,4]
        assert max(r["history_bytes"] for r in hh)==s["history_bytes"]<=42029128
        for r in hh:
            eq(r["slope_bytes"],0 if a=="C" else 1260288)
        for r in up:
            if r["reference"]:
                assert r["length"]<=.0300001 and r["q_final"]<0
                assert max(abs(r["first"]),r["second"])<=1e-6
                if a!="C":
                    assert r["robust"]<0 and r["kkt"]<=1e-5
                    eq(r["robust"],r["q_final"]+r["penalty"])
        eq(s["accepted"],sum(r["reference"] for r in up))
        eq(s["gain_pp"],mean(r["acquired_pct"]-r["before_pct"] for r in cs))
        eq(s["acquired_pct"],mean(r["acquired_pct"] for r in cs))
        eq(s["final_pct"],mean(r["final_pct"] for r in cs))
        eq(s["bwt_pp"],mean(r["final_pct"]-r["acquired_pct"] for r in cs[:-1]))
        eq(s["damage_ce"],mean(r["final_ce"]-r["acquired_ce"] for r in cs[:-1]))
        eq(s["final_pct"],s["acquired_pct"]+.8*s["bwt_pp"])
        s.update(seconds=s["fit_seconds"]+s["memory_seconds"],mib=s["history_bytes"]/2**20,
                 peak_mib=s["peak_bytes"]/2**20,stationary=sum(r["code"]=="stationary" for r in up))
    for i in (48,49,50):
        for t in (1,2):
            points = [r for r in checks if r["seed"]==i and r["task"]==t and
                      (t==1 or r["arm"]!="C")]
            assert len(points)==4-t
            for p in points:
                eq(p["acquired_ce"],points[0]["acquired_ce"])
        e,p = [[r for r in actions if r["arm"]==a and r["seed"]==i and r["task"]==2] for a in "EP"]
        for l,r in zip(e,p,strict=True):
            eq(l["q_final"],r["q_final"])
            eq(l["length"],r["length"])
    by = {}
    for row in probes:
        key = tuple(row[k] for k in ("seed","task","epoch"))
        assert key not in by
        by[key] = row
        group = [r for r in details if tuple(r[k] for k in ("seed","task","epoch"))==key]
        assert [r["measured"] for r in group]==list(range(1,int(row["task"])+1))
        for a in "EP":
            old = [r[a+"_ce"]-r["start_ce"] for r in group[:-1]]
            eq(row[a+"_worst"],max(old))
            eq(row[a+"_old"],mean(old))
            eq(row[a+"_new"],group[-1][a+"_ce"]-group[-1]["start_ce"])
            if not row[a+"_accepted"]:
                assert all(v==0. for v in old)
    paired = []
    for i in (48,49,50):
        group = [by[i,t,e] for t in (3,4,5) for e in (2,5,8)]
        changes = {k:mean(p["E_"+k]-p["P_"+k] for p in group)
                   for k in ("worst","old","new","old_pp","new_pp","length","cancellation")}
        paired.append(dict(seed=i,**changes,
                           changed=sum(p["distance"]>1e-6 for p in group),
                           E_P=index[i,"E"]["final_pct"]-index[i,"P"]["final_pct"],
                           E_C=index[i,"E"]["final_pct"]-index[i,"C"]["final_pct"]))
    save("pairs",paired)
    avg = lambda k: mean(r[k] for r in paired)
    passed = (avg("worst")<0 and sum(r["worst"]<0 for r in paired)>=2 and
              all(avg(k)>=-1e-10 and sum(r[k]>=-1e-10 for r in paired)>=2 for k in ("E_P","E_C")))
    summary = []
    for a in "EPC":
        ss = [index[i,a] for i in (48,49,50)]
        summary.append(dict(arm=a,**{k:mean(r[k] for r in ss) for k in ss[0] if k not in ("seed","arm")}))
        print(a,Counter(r["code"] for r in actions if r["arm"]==a))
    save("summary",summary)
    print("differences", {k:round(avg(k),7) for k in ("worst","old","new","E_P","E_C")})
    print("expand",passed)


if __name__=="__main__":
    main()
