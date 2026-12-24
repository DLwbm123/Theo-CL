"""Reconstruct the shared-start forecasts and separate CE and KL decisions."""
import csv
from itertools import combinations,product
from math import isfinite
from pathlib import Path
import runpy
from statistics import mean

D = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(D.parent/"34"/"review.py"))
SEEDS = (28,29,30,31,32)
MODES = ("C","F","G","S","O","K")
LEVELS = (.5,1.,1.25)
TRAIN = ("seeds","stages","trajectory","updates","history")
TABLES = TRAIN+("ends","paths","extra")
SCORES = ("full","zero","length")


def load(name):
    with (D/(name+".csv")).open() as src:
        return [{k:v if k in ("rule","arm","ranks","code") else float(v) if v else None
                 for k,v in r.items()} for r in csv.DictReader(src)]


def save(name,rows):
    with (D/(name+".csv")).open("w",newline="") as dst:
        writer = csv.DictWriter(dst,list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def avg(values):
    values = [x for x in values if x is not None]
    return mean(values) if values else None


def check(raw,seed):
    assert all(r["seed"]==seed for rows in raw.values() for r in rows)
    assert all(isfinite(v) for rows in raw.values() for r in rows for v in r.values() if isinstance(v,(int,float)))
    assert [len(raw[k]) for k in TABLES if k!="updates"]==[1,10,65,9,54,162,9]
    score = CHECK["audit"](seed,"C",{k:raw[k] for k in TRAIN})
    stages = {r["after"]:r for r in raw["stages"]}
    ends = {(r["task"],r["rule"]):r for r in raw["ends"]}
    paths = {(r["task"],r["rule"],r["level"]):r for r in raw["paths"]}
    assert {r["after"] for r in raw["extra"]}==set(range(1,10))
    for t,k in product(range(2,11),MODES):
        e = ends[t,k]
        assert e["initial_lr"]==(.01 if k=="G" else .05)
        assert 1<=e["selection"]<=e["epochs"]<=200
        assert e["half_quad"]>=-1.e-7 and e["norm2"]>0
        for field in ("train_base","check_base"):
            assert abs(e[field]-ends[t,"C"][field])<1.e-8
        if k=="C":
            for field in ("epochs","selection","validation_loss","validation_pct"):
                assert e[field]==stages[t][field]
        for s in LEVELS:
            r = paths[t,k,s]
            for side in ("train","check"):
                u = r[side+"_r"]
                hit = e[side+"_base"]-e[side+"_end"]>=s
                assert hit==(u is not None)
                label = "raw" if side=="train" else "matched"
                assert all((r[label+"_"+j] is not None)==hit for j in
                           ("old_ce","old_kl","worst","new_pp","old_pp","gain"))
                if hit:
                    assert 0<u<=1
                    assert r[label+"_worst"]>=r[label+"_old_ce"]-1.e-9
                    gain = (e["train_base"]-r["train_ce"] if side=="train" else r["matched_gain"])
                    assert abs(gain-s)<=1.e-5
                    r[side+"_full"] = u*e["linear"]+u*u*e["half_quad"]
                    r[side+"_zero"] = u*u*e["half_quad"]
                    r[side+"_length"] = u*u*e["norm2"]
    return score,paths


def sign(x):
    return 0 if abs(x)<=1.e-10 else (1 if x>0 else -1)


def compare(records,target,without_g=False):
    active = [r for r in records if r["rule"]!="C" and (not without_g or r["rule"]!="G")
              and r["train_r"] is not None and r["check_r"] is not None]
    pairs = [(l,r) for l,r in combinations(active,2) if sign(l[target]-r[target])]
    valid = len(active)>=4 and bool(pairs)
    out = dict(n=len(active),pairs=len(pairs),valid=int(valid))
    for section,j in product(("train","check"),SCORES):
        key = section+"_"+j
        out[key] = mean(.5+.5*sign(l[target]-r[target])*sign(l[key]-r[key])
                        for l,r in pairs) if valid else None
        out[key+"_extra"] = (min(active,key=lambda r:r[key])[target]-min(r[target] for r in active)
                             if valid else None)
    return out


def main():
    data = {n:load(n) for n in TABLES}
    assert all(r["seed"] in SEEDS for rows in data.values() for r in rows)
    summary,order,paired = [],[],[]
    for seed in SEEDS:
        raw = {n:[r for r in rows if r["seed"]==seed] for n,rows in data.items()}
        score,paths = check(raw,seed)
        summary.append(score)
        for t,s in product(range(2,11),LEVELS):
            group = [paths[t,k,s] for k in MODES]
            for target,drop in product(("matched_old_ce","matched_old_kl"),(False,True)):
                order.append(dict(seed=seed,task=t,level=s,target=target,without_g=int(drop),
                                  **compare(group,target,drop)))
            c = group[0]
            for r in group[1:]:
                hit = c["check_r"] is not None and r["check_r"] is not None
                paired.append(dict(seed=seed,task=t,level=s,right=r["rule"],both=int(hit),
                    **{k:c["matched_"+k]-r["matched_"+k] if hit else None
                       for k in ("old_ce","old_kl","new_pp","old_pp","worst")}))
    assert len(order)==540 and len(paired)==675
    save("summary",summary)
    save("ordering",order)
    save("pairs",paired)
    print({k:len(rows) for k,rows in data.items()})
    for target in ("matched_old_ce","matched_old_kl"):
        selected = [r for r in order if r["target"]==target and not r["without_g"] and r["level"]==1. and r["valid"]]
        groups = [[r for r in selected if r["seed"]==s] for s in SEEDS]
        coverage = [len(rows) for rows in groups]
        print(target,coverage)
        if min(coverage)>=7:
            scores = {k:[mean(r["train_"+k] for r in rows) for rows in groups] for k in SCORES}
            for alt in ("length","zero"):
                wins = sum(x>y for x,y in zip(scores["full"],scores[alt]))
                a,b = mean(scores["full"]),mean(scores[alt])
                print(target,alt,a,b,wins,a>.5 and a>b and wins>=4)
    for mode in MODES[1:]:
        groups = [[r["old_ce"] for r in paired if r["seed"]==s and r["level"]==1.
                   and r["right"]==mode and r["both"]] for s in SEEDS]
        coverage = [len(rows) for rows in groups]
        values = [mean(rows) for rows in groups if rows]
        print("C",mode,coverage,avg(values),sum(x<0 for x in values),
              min(coverage)>=7 and mean(values)<0 and sum(x<0 for x in values)>=4)


if __name__=="__main__":
    main()
