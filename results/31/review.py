"""Audit fixed-history training, task-boundary jumps and comparisons to study 30."""
import csv
from math import isclose, isfinite
from pathlib import Path
import runpy
from statistics import mean, stdev

D = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(D.parent/"30"/"review.py"))
BASE = PRIOR["BASE"]
SEEDS = (3,4,5)
MODES = ("T","A")
PAIRS = (("T","R"), ("T","S"), ("T","A"), ("T","B"), ("A","R"), ("A","S"), ("A","B"))
KEYS = [k for k in PRIOR["FIELDS"] if k not in ("changed","kept_changes")]


def load(stem):
    with (D/(stem+".csv")).open() as src:
        return [{k: v if k in ("arm","ranks","code") else float(v)
                 for k,v in row.items()} for row in csv.DictReader(src)]


def save(stem, rows):
    with (D/(stem+".csv")).open("w",newline="") as f:
        out = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def audit(seed, arm, raw):
    tables = []
    for name, keys in PRIOR["TABLES"].items():
        tab = {}
        for r in raw[name]:
            assert (r["seed"],r["arm"]) == (seed,arm)
            assert all(isfinite(x) for x in r.values() if isinstance(x,(int,float)))
            key = (seed, "joint2", *(r[k] for k in keys))
            assert key not in tab
            tab[key] = r
        tables.append(tab)
    BASE["audit"](*tables,seed_ids=(seed,),arms=("joint2",))
    assert all(r["initial_lr"]==.05 and not r["ranks"] for r in raw["stages"])
    assert not any(r["rotated"] for r in raw["updates"])
    layers = ((48,64),(576,128),(512,256),(1024,2048),(2048,2048))
    size = sum(12*n*n + 4*(d*n+d*(d+1)//2+n*(n+1)//2) for n,d in layers)
    info = dict(raw["seeds"][0])
    assert info["peak_bytes"] >= info["history_bytes"] == size
    hist = raw["history"]
    assert sorted(r["after"] for r in hist)==list(range(1,10))
    for r in hist:
        assert (r["seed"],r["arm"]) == (seed,arm)
        assert r["history_bytes"]==size
        assert all(isfinite(r[k]) and r[k]>=0 for k in ("scale","inherited","jump_a","jump_t"))
        assert r["jump_t"]<=2.e-6*(r["scale"]+r["inherited"])
        assert r["jump"]==r["jump_"+arm.lower()]
        if r["after"]==1:
            assert r["jump_t"]==r["jump_a"]==r["inherited"]==0
    curve=raw["trajectory"]
    info["history_mib"] = size/2**20
    info["before_pct"] = mean(r["accuracy_pct"] for r in curve if r["after"]+1==r["task"])
    info["later_acquired_pct"] = mean(r["accuracy_pct"] for r in curve if r["after"]==r["task"]>1)
    info["retention_pp"] = .9*info["bwt_pp"]
    BASE["equal"](info["before_pct"]+info["gain_pp"],info["acquired_pct"])
    first=next(r for r in curve if r["after"]==r["task"]==1)
    stage=next(r for r in raw["stages"] if r["after"]==1)
    return info,(first["accuracy_pct"],first["loss"],stage["epochs"],stage["selection"],
                 stage["validation_loss"],stage["validation_pct"])


def main():
    data={k:load(k) for k in (*PRIOR["TABLES"],"history")}
    assert [len(data[k]) for k in ("seeds","stages","trajectory","history")]==[6,60,390,54]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for group in data.values() for r in group)
    old={k:PRIOR["load"](k) for k in PRIOR["TABLES"]}
    metrics, summary, pairs = {}, [], []
    for s in SEEDS:
        first=[]
        for m in (*MODES,"R","S","B"):
            src,fn=(data,audit) if m in MODES else (old,PRIOR["validate"])
            metrics[s,m],point=fn(s,m,PRIOR["subset"](src,s,m))
            first.append(point)
        for point in first[1:]:
            assert all(isclose(x,y,abs_tol=1.e-8,rel_tol=0.) for x,y in zip(first[0],point))
        for a,b in PAIRS:
            delta={k:metrics[s,a][k]-metrics[s,b][k] for k in KEYS}
            BASE["equal"](delta["final_pct"],delta["acquired_pct"]+delta["retention_pp"])
            pairs.append(dict(seed=s,left=a,right=b,**delta))
    for m in (*MODES,"R","S","B"):
        row=dict(arm=m)
        for k in KEYS:
            vals=[metrics[s,m][k] for s in SEEDS]
            row[k],row[k+"_sd"]=mean(vals),stdev(vals)
        summary.append(row)
    save("summary",summary)
    save("pairs",pairs)
    print("verified", *(len(v) for v in data.values()),len(pairs))
    for a,b in PAIRS:
        v=[r["final_pct"] for r in pairs if r["left"]==a and r["right"]==b]
        print(a,b,round(mean(v),4),round(stdev(v),4),sum(x>0 for x in v))


if __name__=="__main__":
    main()
