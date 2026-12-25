"""Rebuild finite feasible sets and verify official trajectories and paired decisions."""
from itertools import combinations,product
from math import isfinite
from pathlib import Path
import csv
import runpy
from statistics import mean,stdev

D = Path(__file__).resolve().parent
A = runpy.run_path(str(D.parent/"34"/"review.py"))
B = runpy.run_path(str(D.parent/"32"/"review.py"))
equal = A["BASE"]["equal"]
SEEDS = (38,39,40,41,42)
MODES = ("P","W","C","S","G")
TABLES = ("seeds","stages","trajectory","updates","history","grid")
PAIRS = (("P","C"),("P","W"),("P","S"),("P","G"),("W","C"),("C","S"))
KEYS = ("final_pct","acquired_pct","before_pct","gain_pp","retention_pp","forgetting_pp",
        "old_pct","bwt_pp","old_ce","damaged_ce","seconds","choice_seconds","history_mib","peak_mib")


def load(name):
    with (D/(name+".csv")).open() as src:
        return [{k:v if k in ("arm","ranks","code") else float(v)
                 for k,v in row.items()} for row in csv.DictReader(src)]


def save(name,rows):
    with (D/(name+".csv")).open("w",newline="") as dst:
        out = csv.DictWriter(dst,list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def sign(v):
    return 0 if abs(v)<=1.e-10 else (1 if v>0 else -1)


def compare(rows,stage,mode):
    by = {(r["a"],r["b"]):r for r in rows}
    assert len(rows)==81 and set(by)==set(product([i/8 for i in range(9)],repeat=2))
    f = by[1.,1.]
    equal(f["valid_ce"],stage["validation_loss"])
    equal(f["valid_pct"],stage["validation_pct"])
    for r in rows:
        a,b = r["a"],r["b"]
        for k in ("l1","h1","n1","l2","h2","n2","check_base","check_before"):
            equal(r[k],f[k])
        assert min(r["h1"],r["h2"])>=-1.e-7 and r["worst"]>=r["old_ce"]-1.e-9
        equal(r["q"],a*f["l1"]+b*f["l2"]+a*a*f["h1"]+b*b*f["h2"])
        equal(r["distance"],a*a*f["n1"]+b*b*f["n2"])
        assert r["feasible"]==int(r["valid_ce"]<=f["valid_ce"]+1.e-10 and r["valid_pct"]>=f["valid_pct"])
    for k in ("old_ce","old_pp","old_kl","worst"):
        equal(by[0.,0.][k],0)
    good = [r for r in rows if r["feasible"]]
    def best(key):
        return min(good,key=lambda r:(r[key],r["valid_ce"],-r["valid_pct"],-r["a"],-r["b"]))
    q,w = best("q"),best("distance")
    selected = q if mode=="P" else w
    for r in rows:
        assert (r["q_choice"],r["w_choice"],r["selected"])==(r is q,r is w,r is selected)
    pairs = [(u,v) for u,v in combinations(good,2) if sign(u["old_ce"]-v["old_ce"])]
    res = dict(seed=f["seed"],arm=mode,task=f["task"],feasible=len(good),
               different=int(q is not w),unchanged=int(selected is f),pairs=len(pairs))
    for label,choice,key in (("q",q,"q"),("w",w,"distance")):
        res[label+"_extra"] = choice["old_ce"]-min(r["old_ce"] for r in good)
        res[label+"_order"] = (mean(.5+.5*sign(u[key]-v[key])*sign(u["old_ce"]-v["old_ce"])
                                     for u,v in pairs) if pairs else None)
        res[label+"_holds"] = int(choice["check_ce"]<=f["check_ce"]+1.e-10 and
                                  choice["check_pct"]>=f["check_pct"])
    for k in ("a","b","valid_ce","valid_pct","old_ce","old_pp","old_kl","worst","check_ce","check_pct"):
        for label,r in (("q",q),("w",w),("ref",f)):
            res[label+"_"+k] = r[k]
        res["gap_"+k] = q[k]-w[k]
        res["change_"+k] = selected[k]-f[k]
    return res


def audit(seed,mode,raw):
    assert all((r["seed"],r["arm"])==(seed,mode) for rows in raw.values() for r in rows)
    assert all(isfinite(x) for rows in raw.values() for r in rows
               for x in r.values() if isinstance(x,(int,float)))
    mapped = mode if mode in ("S","G") else "C"
    tmp = {k:[dict(r,arm=mapped) for r in raw[k]] for k in TABLES[:-1]}
    score = (A if mapped=="C" else B)["audit"](seed,mapped,tmp)
    score["arm"] = mode
    tr = {(r["after"],r["task"]):r["loss"] for r in raw["trajectory"]}
    score["hurt"] = sum(tr[10,j]>tr[j,j] for j in range(1,10))
    equal(score["choice_seconds"],sum(r["choice_seconds"] for r in raw["stages"]))
    used = mode in ("P","W")
    assert (score["choice_seconds"]>0)==(score["probe_seconds"]>0)==used
    assert len(raw["grid"])==(729 if used else 0)
    comparisons = []
    for stage in raw["stages"]:
        t = stage["after"]
        assert (stage["choice_seconds"]>0)==(used and t>1)
        if t>1 and used:
            comparisons.append(compare([r for r in raw["grid"] if r["task"]==t],stage,mode))
    return score,comparisons


def main():
    data = {k:load(k) for k in TABLES}
    print({k:len(rows) for k,rows in data.items()})
    assert [len(data[k]) for k in TABLES if k!="updates"]==[25,250,1625,135,7290]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for rows in data.values() for r in rows)
    summary,pairs,points = [],[],[]
    for s in SEEDS:
        raw = {m:{k:[r for r in v if r["seed"]==s and r["arm"]==m] for k,v in data.items()}
               for m in MODES}
        scores = {}
        for m in MODES:
            scores[m],part = audit(s,m,raw[m])
            summary.append(scores[m])
            points.extend(part)
        for m in ("P","W","S"):
            for x,y in zip(B["markers"](raw[m],1),B["markers"](raw["C"],1),strict=True):
                equal(x,y)
        for m in ("P","W"):
            for k in ("epochs","selection","validation_loss","validation_pct"):
                equal(raw[m]["stages"][1][k],raw["C"]["stages"][1][k])
        for m,n in PAIRS:
            gap = {k:scores[m][k]-scores[n][k] for k in KEYS}
            equal(gap["final_pct"],gap["acquired_pct"]+gap["retention_pp"])
            pairs.append(dict(seed=s,left=m,right=n,**gap))
    save("summary",summary)
    save("pairs",pairs)
    save("points",points)
    for m,n in PAIRS:
        vals = [r["final_pct"] for r in pairs if (r["left"],r["right"])==(m,n)]
        wins = sum(x>1.e-9 for x in vals)
        print(m,n,mean(vals),stdev(vals),wins,mean(vals)>0 and wins>=4)
    for mode in ("P","W"):
        rows = [[r for r in points if r["seed"]==s and r["arm"]==mode] for s in SEEDS]
        sizes = [sum(r["different"] for r in part) for part in rows]
        vals = [mean(r["gap_old_ce"] for r in part) for part in rows]
        print(mode,"same start",sizes,vals,mean(vals),min(sizes)>=2 and
              mean(vals)<0 and sum(x<0 for x in vals)>=4)


if __name__=="__main__":
    main()
