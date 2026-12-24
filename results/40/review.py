"""Check the frozen CE forecast and late matched comparison from the scalar tables."""
from itertools import product,combinations
from math import isfinite
from pathlib import Path
import runpy
from statistics import mean
import csv

D = Path(__file__).resolve().parent
R = runpy.run_path(str(D.parent/"39"/"review.py"))
SEEDS = (33,34,35,36,37)
MODES,LEVELS,sign = R["MODES"],R["LEVELS"],R["sign"]
TABLES = R["TABLES"]+("late",)
TOL = 1.e-5


def load(name):
    with (D/(name+".csv")).open() as src:
        return [{k:v if k in ("rule","arm","ranks","code") else float(v) if v else None
                 for k,v in r.items()} for r in csv.DictReader(src)]


def save(name,rows):
    with (D/(name+".csv")).open("w",newline="") as dst:
        out = csv.DictWriter(dst,list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def identity(row,label):
    a,b,c = (row[label+"_"+k] for k in ("old_ce","old_kl","residual"))
    assert abs(a-b-c)<1.e-8


def check(raw,seed):
    score,paths = R["check"]({k:raw[k] for k in R["TABLES"]},seed)
    ends = {(r["task"],r["rule"]):r for r in raw["ends"]}
    late = {(r["task"],r["rule"]):r for r in raw["late"]}
    assert len(late)==len(raw["late"])==18
    assert all(r["gradient_bytes"]==2*8*sum(a*b for a,b in
               ((64,48),(128,576),(256,512),(2048,1024),(2048,2048))) for r in raw["extra"])
    for (t,k),e in ends.items():
        identity(e,"end")
        assert abs(e["check_base"]-e["check_end"]-e["end_gain"])<TOL
        for s in LEVELS:
            r = paths[t,k,s]
            u,v = r["train_r"],r["check_r"]
            if v is None:
                assert r["matched_residual"] is None
            else:
                identity(r,"matched")
            if u is None or v is None:
                continue
            for name in ("small","large"):
                r[name] = r["train_full"]+u*e[name]
                r["only_"+name] = u*e[name]
            for name in ("small","large","oracle"):
                r["at_"+name] = r["check_full"]+v*e[name]
                r["kl_"+name] = r["matched_old_kl"]+v*e[name]
            r["at_residual"] = r["check_full"]+r["matched_residual"]
        if k not in ("C","F"):
            continue
        z = late[t,k]
        assert z["seed"]==seed and all(isfinite(x) for x in z.values() if isinstance(x,(int,float)))
        target = max(ends[t,j]["check_end"] for j in ("C","F"))
        assert abs(z["target_ce"]-target)<1.e-8 and abs(z["common"]-e["check_base"]+target)<1.e-8
        assert (z["common"]>0)==(z["r"] is not None)
        if z["r"] is not None:
            identity(z,"late")
            assert 0<z["r"]<=1 and abs(z["common"]-z["late_gain"])<=TOL
            if e["check_end"]==target:
                assert z["r"]==z["tau"]==1 and abs(z["late_old_ce"]-e["end_old_ce"])<1.e-8
            if z["tau"] is not None:
                assert 0<z["tau"]<=1 and abs(target-z["head_ce"])<=TOL
    return score,paths,ends,late


def concordance(candidates):
    active = [r for r in candidates if r["train_r"] is not None and r["check_r"] is not None]
    pairs = list(combinations(active,2))
    out = dict(n=len(active))
    for tag,target,scores in (
        ("ce","matched_old_ce",("small","large","train_full","train_zero","train_length","check_full",
                                "at_small","at_large","at_oracle","at_residual","kl_small","kl_large",
                                "kl_oracle","matched_old_kl","matched_residual")),
        ("kl","matched_old_kl",("train_full","train_zero","train_length")),
        ("res","matched_residual",("only_small","only_large"))):
        valid = [(a,b) for a,b in pairs if sign(a[target]-b[target])]
        ok = len(active)>=4 and bool(valid)
        out[tag+"_pairs"] = len(valid)
        for k in scores:
            out[tag+"_"+k] = (mean(.5+.5*sign(a[target]-b[target])*sign(a[k]-b[k])
                                   for a,b in valid) if ok else None)
            out[tag+"_"+k+"_extra"] = (min(active,key=lambda r:r[k])[target]-min(r[target] for r in active)
                                        if ok else None)
    return out


def paired(t,seed,paths,ends,late):
    c,f = late[t,"C"],late[t,"F"]
    row = dict(seed=seed,task=t,common=c["common"])
    for label,x,y in (("late",c,f),("end",ends[t,"C"],ends[t,"F"]),
                      ("matched",paths[t,"C",1.],paths[t,"F",1.])):
        for k in ("old_ce","old_kl","old_pp","new_pp","worst","gain"):
            key = label+"_"+k
            row[key] = x[key]-y[key] if x[key] is not None and y[key] is not None else None
    row["head_old_ce"] = row["end_old_ce"] if c["tau"] and f["tau"] else None
    return row


def grouped(rows,k):
    return [[r[k] for r in rows if r["seed"]==s and r[k] is not None] for s in SEEDS]


def main():
    data = {n:load(n) for n in TABLES}
    assert all(r["seed"] in SEEDS for rows in data.values() for r in rows)
    summary,order,pairs = [],[],[]
    for seed in SEEDS:
        raw = {k:[r for r in rows if r["seed"]==seed] for k,rows in data.items()}
        score,paths,ends,late = check(raw,seed)
        summary.append(score)
        for t in range(2,11):
            pairs.append(paired(t,seed,paths,ends,late))
            for level,drop in product(LEVELS,(0,1)):
                group = [paths[t,k,level] for k in MODES[1:] if not drop or k!="G"]
                order.append(dict(seed=seed,task=t,level=level,without_g=drop,**concordance(group)))
    assert len(order)==270 and len(pairs)==45
    save("summary",summary)
    save("ordering",order)
    save("pairs",pairs)
    print({k:len(rows) for k,rows in data.items()})
    selected = [r for r in order if r["level"]==1. and not r["without_g"]]
    a = grouped(selected,"ce_small")
    print("coverage",list(map(len,a)))
    if min(map(len,a))>=7:
        first = list(map(mean,a))
        ok = mean(first)>.5
        for k in ("ce_train_full","ce_train_length","ce_large","ce_at_oracle","ce_at_residual",
                  "ce_kl_small","ce_kl_large","ce_kl_oracle","kl_train_full"):
            other = list(map(mean,grouped(selected,k)))
            wins = sum(x>y for x,y in zip(first,other))
            if k in ("ce_train_full","ce_train_length"):
                ok &= mean(first)>mean(other) and wins>=4
            print(k,mean(other),"wins for primary",wins)
        print("primary",mean(first),ok)
    for k in ("late_old_ce","head_old_ce","matched_old_ce","end_old_ce"):
        values = grouped(pairs,k)
        diffs = [mean(x) for x in values if x]
        wins = sum(x<0 for x in diffs)
        print(k,list(map(len,values)),mean(diffs) if diffs else None,wins,
              min(map(len,values))>=7 and mean(diffs)<0 and wins>=4)


if __name__=="__main__":
    main()
