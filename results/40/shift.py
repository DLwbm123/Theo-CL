"""Exploratory comparison on exactly the same pairs at two different displacements."""
from itertools import combinations
from pathlib import Path
from statistics import mean
import runpy

D = Path(__file__).resolve().parent
R = runpy.run_path(str(D/"review.py"))
SEEDS,MODES = R["SEEDS"],R["MODES"]
sign = R["sign"]


def row(s,t,k,x,e):
    result = dict(seed=s,task=t,rule=k)
    for loc,source,r in (("matched",x,x["check_r"]),("end",e,1.)):
        q = e["linear"]*r+e["half_quad"]*r*r
        for name in ("old_ce","old_kl","residual"):
            result[loc+"_"+name] = source[loc+"_"+name]
        result[loc+"_q"] = q
        for name in ("small","large","oracle"):
            result[loc+"_"+name] = q+r*e[name]
    return result


def direction(pair,k):
    return sign(pair[0][k]-pair[1][k])


def compare(s,t,points):
    pairs = [p for p in combinations(points,2) if all(direction(p,l+"_old_ce") for l in ("matched","end"))]
    assert len(points)>=4 and pairs
    result = dict(seed=s,task=t,candidates=len(points),pairs=len(pairs))
    for l in ("matched","end"):
        tag = l+"_"
        for k in ("q","small","large","oracle","old_kl","residual"):
            result[tag+k+"_order"] = mean(.5+.5*direction(p,tag+k)*direction(p,tag+"old_ce")
                                          for p in pairs)
        for k in ("old_ce","old_kl","residual","q"):
            result[tag+k+"_gap"] = mean(abs(x[tag+k]-y[tag+k]) for x,y in pairs)
        result[tag+"kl_dominates"] = mean(abs(x[tag+"old_kl"]-y[tag+"old_kl"])>
                                           abs(x[tag+"residual"]-y[tag+"residual"]) for x,y in pairs)
        result[tag+"hurt"] = sum(r[tag+"old_ce"]>0 for r in points)
    for key in ("old_ce","old_kl","residual","q"):
        result[key+"_reversed"] = mean(direction(p,"matched_"+key)*direction(p,"end_"+key)<0
                                      for p in pairs)
    return result


def main():
    raw = {name:R["load"](name) for name in R["TABLES"]}
    output = []
    for s in SEEDS:
        data = {k:[x for x in v if x["seed"]==s] for k,v in raw.items()}
        _,paths,ends,_ = R["check"](data,s)
        for t in range(2,11):
            rows = [row(s,t,k,paths[t,k,1.],ends[t,k]) for k in MODES[1:]
                    if paths[t,k,1.]["check_r"] is not None and paths[t,k,1.]["train_r"] is not None]
            output.append(compare(s,t,rows))
    assert len(output)==45
    R["save"]("shifts",output)
    for k in list(output[0])[2:]:
        print(k,round(mean(x[k] for x in output),8),sum(x[k] for x in output) if k in
              ("candidates","pairs","matched_hurt","end_hurt") else "")


if __name__=="__main__":
    main()
