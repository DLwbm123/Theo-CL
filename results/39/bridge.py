"""Post-hoc decomposition of the matched label loss. The residual is measured, not predicted."""
from itertools import combinations,product
from pathlib import Path
import runpy
from statistics import mean

D = Path(__file__).resolve().parent
R = runpy.run_path(str(D/"review.py"))
SEEDS,LEVELS,MODES = R["SEEDS"],R["LEVELS"],R["MODES"]
sign = R["sign"]


def equal(rows,key):
    groups = [[r[key] for r in rows if r["seed"]==s] for s in SEEDS]
    assert all(groups)
    return mean(mean(g) for g in groups)


def gap(a,b,key):
    return a[key]-b[key]


def analyze():
    data = {n:R["load"](n) for n in R["TABLES"]}
    details,means = [],[]
    for s in SEEDS:
        raw = {n:[r for r in rows if r["seed"]==s] for n,rows in data.items()}
        _,paths = R["check"](raw,s)
        for r in paths.values():
            if r["check_r"] is not None:
                r["residual"] = r["matched_old_ce"]-r["matched_old_kl"]
        for level,k in product(LEVELS,MODES):
            a = [paths[t,k,level] for t in range(2,11) if paths[t,k,level]["check_r"] is not None]
            assert a and all(r["train_r"] is not None for r in a)
            means.append(dict(seed=s,rule=k,level=level,n=len(a),
                rise=sum(r["matched_old_ce"]>0 for r in a),any_rise=sum(r["matched_worst"]>0 for r in a),
                **{key:mean(r[key] for r in a) for key in
                   ("train_r","check_r","raw_gain","matched_old_ce","matched_old_kl","residual",
                    "matched_old_pp","matched_new_pp","train_full")}))
        for t,level in product(range(2,11),LEVELS):
            a = [paths[t,k,level] for k in MODES[1:]]
            a = [r for r in a if r["train_r"] is not None and r["check_r"] is not None]
            if len(a)<4:
                continue
            pairs = [(u,v) for u,v in combinations(a,2) if sign(gap(u,v,"matched_old_ce"))]
            row = dict(seed=s,task=t,level=level,n=len(a),pairs=len(pairs),
                       rise=sum(r["matched_old_ce"]>0 for r in a))
            for key in ("matched_old_ce","matched_old_kl","residual","train_full"):
                row[key+"_span"] = mean(abs(gap(u,v,key)) for u,v in pairs)
                row[key+"_agreement"] = mean(.5+.5*sign(gap(u,v,key))*sign(gap(u,v,"matched_old_ce"))
                                            for u,v in pairs)
            diffs = [(gap(a,b,"matched_old_kl"),gap(a,b,"residual"),gap(a,b,"train_full"))
                     for a,b in pairs]
            row["opposed"] = mean(kl*z<0 for kl,z,q in diffs)
            row["kl_dominates"] = mean(abs(kl)>abs(z) for kl,z,q in diffs)
            row["sufficient"] = mean(abs(q)>abs(q-kl)+abs(z) for kl,z,q in diffs)
            details.append(row)
    return details,means


def main():
    details,means = analyze()
    R["save"]("gaps",details)
    R["save"]("rules",means)
    for level in LEVELS:
        a = [r for r in details if r["level"]==level]
        print(level,len(a),sum(r["n"] for r in a),sum(r["rise"] for r in a),
              {k:round(equal(a,k),8) for k in a[0] if k.endswith(("_agreement","_span"))})


if __name__=="__main__":
    main()
