"""Recompute all paired contrasts on the five new seeds. No prior scores are pooled."""
import csv
from math import isclose, isfinite
from pathlib import Path
import runpy
from statistics import mean, stdev

D = Path(__file__).resolve().parent
PRIOR = runpy.run_path(str(D.parent/"30"/"review.py"))
BASE = PRIOR["BASE"]
SEEDS = (6,7,8,9,10)
MODES = ("T","S","R","L","A","G")
PAIR_LIST = (("T","S"), ("T","R"), ("T","L"), ("T","A"), ("T","G"), ("L","A"), ("R","S"))
KEYS = [k for k in PRIOR["FIELDS"] if k not in ("changed","kept_changes")] + ["peak_mib"]
NAMES = ("seeds","stages","trajectory","updates","history")


def load(stem):
    with (D/(stem+".csv")).open() as src:
        return [{k:v if k in ("arm","ranks","code") else float(v)
                 for k,v in row.items()} for row in csv.DictReader(src)]


def save(stem, data):
    with (D/(stem+".csv")).open("w",newline="") as dst:
        out = csv.DictWriter(dst, list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def check_memory(mode, raw):
    h = raw["history"]
    stages = raw["stages"]
    info = raw["seeds"][0]
    if mode in ("T","A","L"):
        layers = ((48,64),(576,128),(512,256),(1024,2048),(2048,2048))
        size = sum(12*n*n+4*(n*d+n*(n+1)//2+d*(d+1)//2) for n,d in layers)
        assert sorted(r["after"] for r in h)==list(range(1,10))
        chosen = {"T":"jump_t", "A":"jump_a", "L":"inherited"}[mode]
        for r in h:
            assert r["history_bytes"]==size
            assert min(r[k] for k in ("inherited","scale","jump_t","jump_a")) >= 0
            assert r["jump"] == r[chosen]
            assert r["jump_t"] <= 2e-6*(r["scale"]+r["inherited"])
            if r["after"]==1:
                assert r["inherited"]==r["jump_a"]==r["jump_t"]==0
    else:
        # In this implementation G also stores one (unit) weight per basis vector.
        assert not h
        size = PRIOR["history_mib"]("S" if mode=="G" else mode, stages)*2**20
    assert info["history_bytes"] == size and info["peak_bytes"] > 0
    return size/2**20


def audit(s, mode, raw):
    assert mode in MODES
    for group in raw.values():
        for row in group:
            assert (s,mode) == (row["seed"],row["arm"])
            assert all(isfinite(x) for x in row.values() if isinstance(x,(float,int)))
    label = {"S":"sgp05","G":"gpm"}.get(mode,"joint2")
    tables=[]
    for name, keys in PRIOR["TABLES"].items():
        entries={}
        for r in raw[name]:
            key = (s,label,*(r[k] for k in keys))
            assert key not in entries
            entries[key] = r
        tables.append(entries)
    BASE["audit"](*tables,seed_ids=(s,),arms=(label,))
    for r in raw["stages"]:
        assert r["initial_lr"] == (.01 if mode=="G" else .05)
        assert bool(r["ranks"]) == (mode in ("S","G") and r["after"]<10)
    assert not any(r["rotated"] for r in raw["updates"])
    info = dict(raw["seeds"][0])
    info["history_mib"] = check_memory(mode,raw)
    info["peak_mib"] = info["peak_bytes"]/2**20
    rows = raw["trajectory"]
    info["before_pct"] = mean(r["accuracy_pct"] for r in rows if r["after"]+1==r["task"])
    info["later_acquired_pct"] = mean(r["accuracy_pct"] for r in rows if r["after"]==r["task"]>1)
    info["retention_pp"] = .9*info["bwt_pp"]
    BASE["equal"](info["before_pct"]+info["gain_pp"],info["acquired_pct"])
    return info


def markers(raw, stage):
    row=next(r for r in raw["stages"] if r["after"]==stage)
    values=[row[k] for k in ("epochs","selection","validation_loss","validation_pct")]
    for r in sorted(raw["trajectory"],key=lambda x:x["task"]):
        if r["after"]==stage:
            values.extend((r["loss"],r["accuracy_pct"]))
    return values


def main():
    data={name:load(name) for name in NAMES}
    assert [len(data[k]) for k in ("seeds","stages","trajectory","history")]==[30,300,1950,135]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for group in data.values() for r in group)
    metrics,summary,pairs={},[],[]
    for s in SEEDS:
        subset={m:PRIOR["subset"](data,s,m) for m in MODES}
        for m in MODES:
            metrics[s,m]=audit(s,m,subset[m])
        for stage, arms in ((1,"TSRLA"),(2,"TLA")):
            ref=markers(subset["T"],stage)
            for m in arms[1:]:
                actual=markers(subset[m],stage)
                assert len(ref)==len(actual)
                if not all(isclose(x,y,abs_tol=1e-8,rel_tol=0.) for x,y in zip(ref,actual)):
                    raise ValueError(("match", s, m, stage, ref, actual))
        for a,b in PAIR_LIST:
            v={k:metrics[s,a][k]-metrics[s,b][k] for k in KEYS}
            BASE["equal"](v["final_pct"],v["acquired_pct"]+v["retention_pp"])
            pairs.append(dict(seed=s,left=a,right=b,**v))
    for m in MODES:
        r=dict(arm=m)
        for k in KEYS:
            values=[metrics[s,m][k] for s in SEEDS]
            r[k],r[k+"_sd"]=mean(values),stdev(values)
        summary.append(r)
    save("summary",summary)
    save("pairs",pairs)
    print("verified",*(len(data[name]) for name in NAMES),len(pairs))
    for a,b in PAIR_LIST:
        values=[r["final_pct"] for r in pairs if (r["left"],r["right"])==(a,b)]
        print(a,b,round(mean(values),5),round(stdev(values),5),sum(x>0 for x in values))


if __name__=="__main__":
    main()
