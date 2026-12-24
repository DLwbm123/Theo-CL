"""Validate the epoch guard, matched controls and all original trajectory metrics."""
import csv
from math import isclose
from pathlib import Path
import runpy
from statistics import mean, stdev

D = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(D.parent/"34"/"review.py"))
PREV,BASE = CHECK["PREV"],CHECK["BASE"]
SEEDS = (17,18,19)
MODES = ("W","C","S","V","M","T")
NAMES,KEYS,CAP = CHECK["NAMES"],CHECK["KEYS"],CHECK["CAP"]
PAIR_LIST = (("W","C"),("W","V"),("W","S"),("W","M"),("W","T"),
             ("V","C"),("C","S"),("M","S"),("T","S"),("C","M"),("C","T"))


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
        return CHECK["audit"](seed,mode,raw)
    assert mode in ("W","V","C")
    assert all((r["seed"],r["arm"])==(seed,mode) for rows in raw.values() for r in rows)
    mapped = {k:[dict(r,arm="C") for r in rows] for k,rows in raw.items()}
    result = CHECK["audit"](seed,"C",mapped)
    result["arm"] = mode
    for r in raw["updates"]:
        assert r["samples"]==4750 and r["witness_norm"]>0
        assert r["raw_ref"] in (0,1)
        if r["raw_ref"]:
            assert 0<r["raw_length"]<=.03+1.e-7 and r["raw_q"]<0
            assert max(abs(r["raw_a"]),r["raw_b"])<=1.e-6
        else:
            assert r["raw_path"]==0
        conflict = int(r["raw_ref"] and r["raw_path"]>1.e-7)
        assert r["conflict"]==conflict and r["retried"]==int(conflict and mode=="W")
        assert abs(r["path_effect"])<=r["length"]+1.e-8
        if mode!="C":
            assert r["path_effect"]<=1.e-7
        if mode=="C" or not conflict:
            assert r["reference"]==r["raw_ref"] and r["path_effect"]==r["raw_path"]
            assert r["q_final"]==r["raw_q"] and r["length"]==r["raw_length"]
        elif mode=="V":
            assert r["code"]=="veto" and not r["reference"]
        else:
            assert abs(r["path_effect"])<=1.e-7
        if not r["reference"]:
            assert r["path_effect"]==r["length"]==0
    return result


def common_start(groups):
    # Each arm must see the same epoch history and proposal up to its first conflict.
    starts = {k:sorted(groups[k]["updates"],key=lambda r:(r["task"],r["epoch"])) for k in "WCV"}
    count = 0
    for a,b,c in zip(starts["W"],starts["C"],starts["V"]):
        count += 1
        for key in ("task","epoch","witness_norm","raw_path","raw_ref","raw_length","raw_q","conflict"):
            assert all(isclose(a[key],x[key],rel_tol=1.e-7,abs_tol=1.e-8) for x in (b,c)), (key,count)
        if a["conflict"]:
            break
    assert count>0
    print("common prefix",count)


def main():
    data = {name:load(name) for name in NAMES}
    assert [len(data[k]) for k in ("seeds","stages","trajectory","history")]==[18,180,1170,135]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for group in data.values() for r in group)
    scores,summary,pairs = {},[],[]
    for s in SEEDS:
        raw = {m:PREV["PRIOR"]["subset"](data,s,m) for m in MODES}
        for m in MODES:
            scores[s,m] = audit(s,m,raw[m])
        common_start(raw)
        ref = PREV["markers"](raw["W"],1)
        for m in MODES[1:]:
            other = PREV["markers"](raw[m],1)
            assert len(ref)==len(other) and all(abs(a-b)<=1.e-8 for a,b in zip(ref,other))
        first = {m:next(r for r in raw[m]["history"] if r["after"]==1) for m in "WCVM"}
        for m in "CV":
            for i in range(10):
                assert first["W"][f"rank_{i}"]==first[m][f"rank_{i}"]
        assert all(abs(first[m]["inverse_rms"]-first["W"]["inverse_rms"])<1.e-8 for m in "CVM")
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
                    for r in data["history"] if r["arm"]=="W")]
    for l,r in PAIR_LIST:
        sub = [x for x in pairs if (x["left"],x["right"])==(l,r)]
        delta = [x["final_pct"] for x in sub]
        wins = sum(v>1.e-9 for v in delta)
        print(l,r,round(mean(delta),5),round(stdev(delta),5),wins)
        if l=="W" and r in ("C","V","S"):
            criteria.append(mean(delta)>0 and wins>=2)
            if r=="C":
                criteria.append(mean(x["acquired_pct"] for x in sub)>0 and
                                sum(x["acquired_pct"]>1.e-9 for x in sub)>=2)
        if l=="W" and r in ("M","T"):
            criteria.append(mean(delta)>=-.50)
    print("memory, final C, acquisition C, final V, final S, vs M, vs T",criteria)


if __name__=="__main__":
    main()
