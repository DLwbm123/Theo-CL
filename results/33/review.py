"""Check the five paired arms and reproduce the three-seed screening criteria."""
import csv
from math import isclose, isfinite
from pathlib import Path
import runpy
from statistics import mean, stdev

D = Path(__file__).resolve().parent
PREV = runpy.run_path(str(D.parent/"32"/"review.py"))
BASE = PREV["BASE"]
SEEDS = (11,12,13)
MODES = ("M","S","L","F","T")
NAMES = PREV["NAMES"]
PAIR_LIST = (("M","S"),("M","F"),("M","T"),("M","L"),("T","S"),("L","S"),("F","S"))
KEYS = PREV["KEYS"]


def load(stem):
    with (D/(stem+".csv")).open() as src:
        return [{k:v if k in ("arm","ranks","code") else float(v)
                 for k,v in row.items() if v!="" or k=="ranks"} for row in csv.DictReader(src)]


def save(stem, data):
    with (D/(stem+".csv")).open("w",newline="") as dst:
        out = csv.DictWriter(dst, list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def audit(seed, mode, raw):
    if mode in ("T","L","S"):
        return PREV["audit"](seed, mode, raw)
    assert mode in ("M","F")
    for rows in raw.values():
        for r in rows:
            assert (seed, mode) == (r["seed"],r["arm"])
            assert all(isfinite(x) for x in r.values() if isinstance(x,(int,float)))
    label = "joint2" if mode=="M" else "ridge"
    keyed = []
    for name,fields in PREV["PRIOR"]["TABLES"].items():
        group = {(seed,label,*(r[k] for k in fields)):r for r in raw[name]}
        assert len(group)==len(raw[name])
        keyed.append(group)
    BASE["audit"](*keyed, seed_ids=(seed,), arms=(label,))
    assert all(r["initial_lr"]==.05 and not r["ranks"] for r in raw["stages"])
    assert not any(r["rotated"] for r in raw["updates"])
    rows = raw["history"]
    assert sorted(r["after"] for r in rows)==list(range(1,10))
    layers = ((48,64),(576,128),(512,256),(1024,2048),(2048,2048))
    size = 4*sum(n*(n+1)//2+(mode=="M")*n*d for n,d in layers)
    assert all(r["history_bytes"]==size and 0<=r["inverse_rms"]<=.01 for r in rows)
    score = dict(raw["seeds"][0])
    assert score["history_bytes"]==size and score["peak_bytes"]>0
    score.update(history_mib=size/2**20, peak_mib=score["peak_bytes"]/2**20,
                 before_pct=mean(r["accuracy_pct"] for r in raw["trajectory"] if r["after"]+1==r["task"]),
                 later_acquired_pct=mean(r["accuracy_pct"] for r in raw["trajectory"] if r["after"]==r["task"]>1),
                 retention_pp=.9*score["bwt_pp"])
    BASE["equal"](score["before_pct"]+score["gain_pp"],score["acquired_pct"])
    return score


def main():
    data = {name:load(name) for name in NAMES}
    assert [len(data[k]) for k in ("seeds","stages","trajectory","history")]==[15,150,975,108]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for group in data.values() for r in group)
    scores,summary,pairs = {},[],[]
    for s in SEEDS:
        raw = {m:PREV["PRIOR"]["subset"](data,s,m) for m in MODES}
        for m in MODES:
            scores[s,m] = audit(s,m,raw[m])
        for stage,arms in ((1,MODES),(2,("T","L"))):
            ref = PREV["markers"](raw[arms[0]],stage)
            for m in arms[1:]:
                other = PREV["markers"](raw[m],stage)
                assert len(ref)==len(other)
                assert all(isclose(x,y,abs_tol=1e-8,rel_tol=0.) for x,y in zip(ref,other)), (s,m,stage)
        a,b = [next(r["inverse_rms"] for r in raw[m]["history"] if r["after"]==1) for m in ("M","F")]
        assert isclose(a,b,abs_tol=1.e-10,rel_tol=1.e-6)
        for l,r in PAIR_LIST:
            gap = {k:scores[s,l][k]-scores[s,r][k] for k in KEYS}
            BASE["equal"](gap["final_pct"],gap["acquired_pct"]+gap["retention_pp"])
            pairs.append(dict(seed=s,left=l,right=r,**gap))
    for m in MODES:
        x = dict(arm=m)
        for k in KEYS:
            values = [scores[s,m][k] for s in SEEDS]
            x[k],x[k+"_sd"] = mean(values),stdev(values)
        summary.append(x)
    save("summary",summary)
    save("pairs",pairs)
    print("verified",*(len(data[k]) for k in NAMES), len(pairs))
    criteria = [all(scores[s,"M"]["history_mib"]<=36 and
                    scores[s,"M"]["history_mib"]<scores[s,"S"]["history_mib"] for s in SEEDS)]
    for l,r in PAIR_LIST:
        delta = [x["final_pct"] for x in pairs if (x["left"],x["right"])==(l,r)]
        wins = sum(v>1.e-9 for v in delta)
        print(l,r,round(mean(delta),5),round(stdev(delta),5),wins)
        if l=="M" and r in ("S","F"):
            criteria.append(mean(delta)>0 and wins>=2)
        if l=="M" and r=="T":
            criteria.append(mean(delta)>=-.5)
    print("memory, vs S, vs F, vs T",criteria)


if __name__=="__main__":
    main()
