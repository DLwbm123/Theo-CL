"""Verify measured progress, the matched alternatives and the full paired curves."""
import csv
from math import isclose, isfinite
from pathlib import Path
import runpy
from statistics import mean, stdev

D = Path(__file__).resolve().parent
PREVIOUS = runpy.run_path(str(D.parent/"35"/"review.py"))
CHECK,PREV,BASE = (PREVIOUS[k] for k in ("CHECK","PREV","BASE"))
SEEDS = (20,21,22)
MODES = ("J","C","S","I","W","G")
NAMES,KEYS,CAP = CHECK["NAMES"],CHECK["KEYS"],CHECK["CAP"]
# I-W is an additional descriptive contrast. It does not enter the six criteria.
PAIR_LIST = (("J","C"),("J","I"),("J","S"),("J","W"),("J","G"),("I","C"),
             ("W","C"),("C","S"),("I","S"),("W","S"),("I","W"))


def load(stem):
    with (D/(stem+".csv")).open() as src:
        return [{k:v if k in ("arm","ranks","code") else float(v)
                 for k,v in row.items() if v!="" or k=="ranks"} for row in csv.DictReader(src)]


def save(stem, data):
    with (D/(stem+".csv")).open("w",newline="") as dst:
        out = csv.DictWriter(dst, list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def confirm(r,mode):
    assert r["solved"]==r["reference"] and r["used"] in (0,1)
    if not r["solved"]:
        assert not any(r[k] for k in ("used","j_measured","i_measured","probe_change","length"))
        return
    assert 0<r["base_len"]<=.0300001 and r["base_q"]<0 and r["base_gain"]>0
    assert abs(r["base_a"])<=1.e-6 and r["base_b"]<=1.e-6
    assert 0<=r["start_fraction"]<=r["fraction"]<=r["upper"]<=1
    assert 0<=r["inner_error"]<=1.e-8 and r["upper"]-r["fraction"]<=3.e-10
    assert 0<r["ideal_drop"] and isclose(r["ideal_drop"]*r["fraction"],r["drop"],abs_tol=1.e-12)
    assert max(r["fraction"],r["i_pred"])-1.e-7<=r["j_pred"]<=1.+1.e-7
    for a in ("j_","i_"):
        assert 0<=r[a+"radius"]<=r["base_len"]+1.1e-7
        assert r[a+"measured"] in (0,1)
        good = (r[a+"measured"] and 0<r[a+"length"]<=.0300001 and
                abs(r[a+"length"]-r[a+"radius"])<=1.e-7 and abs(r[a+"first"])<=1.e-6 and
                abs(r[a+"second"]+r["drop"])<=1.e-6 and
                r[a+"second"]<min(0.,r["base_b"])-1.e-7 and r[a+"cost"]<0)
        assert r[a+"valid"]==int(good)
    chosen = mode.lower()+"_"
    assert r["used"]==int(mode!="C" and r[chosen+"valid"])
    assert (r["code"]=="progress")==bool(r["used"])
    if r["used"]:
        expected = [r[chosen+k] for k in ("length","first","second","cost","probe")]
    else:
        expected = [r["base_"+k] for k in ("len","a","b","q","probe")]
    for k,v in zip(("length","first","second","q_final","probe_change"),expected,strict=True):
        BASE["equal"](r[k],v)


def audit(seed,mode,raw):
    if mode in ("S","G"):
        return PREV["audit"](seed,mode,raw)
    if mode=="W":
        return PREVIOUS["audit"](seed,mode,raw)
    assert mode in ("J","I","C")
    assert all((r["seed"],r["arm"])==(seed,mode) for rows in raw.values() for r in rows)
    mapped = {k:[dict(r,arm="C") for r in rows] for k,rows in raw.items()}
    result = CHECK["audit"](seed,"C",mapped)
    result["arm"] = mode
    for r in raw["updates"]:
        assert all(isfinite(v) for v in r.values() if isinstance(v,(float,int)))
        confirm(r,mode)
    return result


def common_start(raw):
    # The first J/I/C calibration and both finite alternatives must match.
    first = {k:raw[k]["updates"][0] for k in "JIC"}
    for k in "IC":
        for name,val in first["J"].items():
            if name.startswith(("base_","j_","i_")) or name in (
                    "task","epoch","solved","fraction","start_fraction","drop","ideal_drop"):
                assert isclose(first[k][name],val,rel_tol=1.e-7,abs_tol=1.e-8),(k,name)
    for k in "JICW":
        old = raw["J"]["history"][0]
        row = raw[k]["history"][0]
        for i in range(10):
            assert old[f"rank_{i}"]==row[f"rank_{i}"]
        for field in ("inverse_rms","error_opt","error_uniform"):
            BASE["equal"](old[field],row[field])
    ref = PREV["markers"](raw["J"],1)
    for m in "CSIW":
        other = PREV["markers"](raw[m],1)
        assert len(ref)==len(other) and all(abs(a-b)<=1.e-8 for a,b in zip(ref,other))


def main():
    data = {name:load(name) for name in NAMES}
    assert [len(data[k]) for k in ("seeds","stages","trajectory","history")]==[18,180,1170,108]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for group in data.values() for r in group)
    scores,summary,pairs = {},[],[]
    for s in SEEDS:
        raw = {m:PREV["PRIOR"]["subset"](data,s,m) for m in MODES}
        for m in MODES:
            scores[s,m] = audit(s,m,raw[m])
        common_start(raw)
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
    assert len(pairs)==33
    save("summary",summary)
    save("pairs",pairs)
    print("verified",*(len(data[k]) for k in NAMES),len(pairs))
    checks = {"memory":all(r["history_bytes"]<=CAP and
                           r["history_bytes"]<scores[r["seed"],"S"]["history_bytes"]
                           for r in data["history"] if r["arm"]=="J")}
    for l,r in PAIR_LIST:
        sub = [x for x in pairs if (x["left"],x["right"])==(l,r)]
        delta = [x["final_pct"] for x in sub]
        wins = sum(v>1.e-9 for v in delta)
        print(l,r,round(mean(delta),5),round(stdev(delta),5),wins)
        if l=="J" and r in ("C","I","S"):
            checks["final_"+r] = mean(delta)>0 and wins>=2
            if r=="C":
                acq = [x["acquired_pct"] for x in sub]
                checks["acquisition_C"] = mean(acq)>0 and sum(v>1.e-9 for v in acq)>=2
        if l=="J" and r=="W":
            checks["final_W"] = mean(delta)>=-.50
    assert len(checks)==6
    print(checks)


if __name__=="__main__":
    main()
