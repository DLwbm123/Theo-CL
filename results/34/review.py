"""Audit the six paired runs, task measurements, planned contrasts and byte cap."""
import csv
from math import isfinite
from pathlib import Path
import runpy
from statistics import mean, stdev

D = Path(__file__).resolve().parent
OLD = runpy.run_path(str(D.parent/"33"/"review.py"))
PREV,BASE = OLD["PREV"],OLD["BASE"]
SEEDS = (14,15,16)
MODES = ("C","S","M","U","D","T")
NAMES,KEYS = OLD["NAMES"],OLD["KEYS"]
DIMS = (64,48,128,576,256,512,2048,1024,2048,2048)
UNIFORM = tuple(min(125,n-1) for n in DIMS)
CAP = 42_029_128
PAIR_LIST = (("C","S"),("C","M"),("C","T"),("C","U"),("C","D"),
             ("U","T"),("D","M"),("T","S"),("M","S"),("U","S"),("D","S"))


def load(stem):
    with (D/(stem+".csv")).open() as src:
        return [{k:v if k in ("arm","ranks","code") else float(v)
                 for k,v in row.items() if v!="" or k=="ranks"} for row in csv.DictReader(src)]


def save(stem, data):
    with (D/(stem+".csv")).open("w",newline="") as dst:
        out = csv.DictWriter(dst, list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def audit(seed,mode,raw):
    if mode in ("M","T","S"):
        return OLD["audit"](seed,mode,raw)
    assert mode in ("C","U","D")
    for rows in raw.values():
        for r in rows:
            assert (seed,mode)==(r["seed"],r["arm"])
            assert all(isfinite(x) for x in r.values() if isinstance(x,(int,float)))
    keyed = []
    for name,fields in PREV["PRIOR"]["TABLES"].items():
        group = {(seed,"joint2",*(r[k] for k in fields)):r for r in raw[name]}
        assert len(group)==len(raw[name])
        keyed.append(group)
    BASE["audit"](*keyed,seed_ids=(seed,),arms=("joint2",))
    assert all(r["initial_lr"]==.05 and not r["ranks"] for r in raw["stages"])
    assert not any(r["rotated"] for r in raw["updates"])
    rows = sorted(raw["history"],key=lambda r:r["after"])
    assert [r["after"] for r in rows]==list(range(1,10))
    for r in rows:
        ranks = tuple(r[f"rank_{i}"] for i in range(10))
        assert all(v==int(v) and 0<=v<n for v,n in zip(ranks,DIMS))
        fixed = sum(n*d+n*(n+1)//2 for d,n in zip(DIMS[::2],DIMS[1::2]))
        size = 4*(fixed+10+sum(v*n for v,n in zip(ranks,DIMS)))
        assert size==r["history_bytes"]<=CAP
        if mode=="U":
            assert ranks==UNIFORM and size==CAP
        assert 0<=r["trace_error"]<=1.e-5 and 0<=r["inverse_rms"]<=.01
        assert 0<=r["error_opt"]<=r["error_uniform"]+1.e-8<=1.+1.e-8
        assert min(r[k] for k in ("jump","inherited","scale"))>=0
        if mode=="D":
            assert r["jump"]==r["inherited"]
        else:
            assert r["jump"]<=2.e-6*(r["scale"]+r["inherited"])
        if r["after"]==1:
            assert r["jump"]==r["inherited"]==0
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
    assert [len(data[k]) for k in ("seeds","stages","trajectory","history")]==[18,180,1170,135]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for group in data.values() for r in group)
    scores,summary,pairs = {},[],[]
    for s in SEEDS:
        raw = {m:PREV["PRIOR"]["subset"](data,s,m) for m in MODES}
        for m in MODES:
            scores[s,m] = audit(s,m,raw[m])
        for stage,arms in ((1,MODES),(2,("C","D"))):
            ref = PREV["markers"](raw[arms[0]],stage)
            for m in arms[1:]:
                other = PREV["markers"](raw[m],stage)
                assert len(ref)==len(other)
                assert all(abs(x-y)<=1e-8 for x,y in zip(ref,other)), (s,m,stage)
        first = {m:next(r for r in raw[m]["history"] if r["after"]==1) for m in "CDUM"}
        for field in ("inverse_rms","error_opt","error_uniform"):
            for m in ("DUM" if field=="inverse_rms" else "DU"):
                assert abs(first["C"][field]-first[m][field])<1.e-8
        for i in range(10):
            assert first["C"][f"rank_{i}"]==first["D"][f"rank_{i}"]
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
    criteria = [all(r["history_bytes"]<=CAP and
                    r["history_bytes"]<scores[r["seed"],"S"]["history_bytes"]
                    for r in data["history"] if r["arm"]=="C")]
    for l,r in PAIR_LIST:
        sub = [x for x in pairs if (x["left"],x["right"])==(l,r)]
        delta = [x["final_pct"] for x in sub]
        wins = sum(v>1.e-9 for v in delta)
        print(l,r,round(mean(delta),5),round(stdev(delta),5),wins)
        if l=="C" and r in ("S","M"):
            criteria.append(mean(delta)>0 and wins>=2)
            if r=="M":
                criteria.append(mean(x["retention_pp"] for x in sub)>0)
        if l=="C" and r=="T":
            criteria.append(mean(delta)>=-.5)
    print("memory, vs S, vs M, retention vs M, vs T",criteria)


if __name__=="__main__":
    main()
