"""Reconstruct the training panel and offline, validation-only cost comparisons."""
import csv
from itertools import combinations
from math import isfinite
from pathlib import Path
import runpy
from statistics import mean,stdev

D = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(D.parent/"34"/"review.py"))
PREV,OLD,BASE = CHECK["PREV"],CHECK["OLD"],CHECK["BASE"]
SEEDS = (23,24,25,26,27)
MODES = ("C","S","F","G")
KEYS,CAP = CHECK["KEYS"],CHECK["CAP"]
NAMES = ("seeds","stages","trajectory","updates","history","paths")
PAIRS = (("C","S"),("C","F"),("C","G"),("F","S"))
LEVELS = (.50,1.,1.25)
WEIGHTS = (0.,.25,.50,.75,1.)


def load(stem):
    with (D/(stem+".csv")).open() as src:
        return [{k:v if k in ("arm","ranks","code") else float(v)
                 for k,v in row.items() if v!="" or k=="ranks"} for row in csv.DictReader(src)]


def save(stem, data, fields=None):
    with (D/(stem+".csv")).open("w",newline="") as dst:
        out = csv.DictWriter(dst, fields or list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def audit(seed,mode,raw):
    for group in raw.values():
        for r in group:
            assert (r["seed"],r["arm"])==(seed,mode)
            assert all(isfinite(v) for v in r.values() if isinstance(v,(int,float)))
    training = {name:raw[name] for name in NAMES[:-1]}
    validator = CHECK if mode=="C" else OLD if mode=="F" else PREV
    score = validator["audit"](seed,mode,training)
    assert score["probe_seconds"]>0 and score["probe_peak_bytes"]>0
    assert (score["fork_seconds"]>0)==(score["fork_peak_bytes"]>0)==(mode=="C")
    stages = {r["after"]:r for r in raw["stages"]}
    want = WEIGHTS if mode=="C" else (1.,)
    rows = raw["paths"]
    paths = {(r["task"],r["alpha"],r["level"]):r for r in rows}
    assert len(rows)==len(paths)==27*len(want)
    for j in range(2,11):
        ref = paths[j,1.,1.]
        assert abs(ref["endpoint_ce"]-stages[j]["validation_loss"])<1.e-6
        BASE["equal"](ref["endpoint_pct"],stages[j]["validation_pct"])
        if mode=="C":
            assert 1<=ref["fork_selection"]<=ref["fork_epochs"]<=200
        else:
            assert ref["fork_selection"]==ref["fork_epochs"]==0
        for a in want:
            end = paths[j,a,1.]
            for k in ("base_ce","base_pct","prior_ce","prior_pct","fork_selection","fork_epochs"):
                BASE["equal"](ref[k],end[k])
            for level in LEVELS:
                r = paths[j,a,level]
                for k in ("base_ce","base_pct","prior_ce","prior_pct","fork_selection","fork_epochs",
                          "endpoint_ce","endpoint_pct","endpoint_old_ce","endpoint_old_pct","linear","half_quad"):
                    BASE["equal"](r[k],end[k])
                assert min(r[k] for k in ("base_ce","endpoint_ce","current_ce","prior_ce",
                                           "endpoint_old_ce","matched_old_ce","movement2"))>=0
                for k in ("base_pct","endpoint_pct","current_pct","prior_pct","endpoint_old_pct","matched_old_pct"):
                    assert 0<=r[k]<=100
                assert r["matched"]==int(r["base_ce"]-r["endpoint_ce"]>=level)
                t = r["fraction"]
                if r["matched"]:
                    assert 0<t<=1 and abs(r["base_ce"]-r["current_ce"]-level)<=1.e-5
                else:
                    assert t==r["proxy"]==r["movement2"]==r["old_change"]==0
                BASE["equal"](r["matched_old_ce"]-r["prior_ce"],r["old_change"])
                BASE["equal"](r["matched_old_pct"]-r["prior_pct"],r["old_acc_change"])
                BASE["equal"](t*r["linear"]+t*t*r["half_quad"],r["proxy"])
                if mode!="C":
                    assert r["linear"]==r["half_quad"]==0
    return score


def common(raw):
    for m in ("F","S"):
        ref = PREV["markers"](raw["C"],1)
        other = PREV["markers"](raw[m],1)
        assert len(ref)==len(other) and all(abs(x-y)<=1.e-8 for x,y in zip(ref,other))
    def first(m,a):
        return next(v for v in raw[m]["paths"] if v["task"]==2 and v["alpha"]==a and v["level"]==1.)
    b = first("C",0.)
    f = first("F",1.)
    for k in ("base_ce","endpoint_ce","endpoint_pct","prior_ce","endpoint_old_ce","endpoint_old_pct"):
        BASE["equal"](b[k],f[k])
    stage = next(v for v in raw["F"]["stages"] if v["after"]==2)
    assert b["fork_selection"]==stage["selection"] and b["fork_epochs"]==stage["epochs"]


def count_order(candidates,key):
    agree = total = 0
    for a,b in combinations(candidates,2):
        predicted = a[key]-b[key]
        actual = a["old_change"]-b["old_change"]
        if predicted!=0 and actual!=0:
            total += 1
            agree += int(predicted*actual>0)
    return agree,total


def analyze(raw,seed,level):
    # Incomplete comparisons remain in paths.csv, never imputed.
    comparisons = []
    for j in range(2,11):
        group = sorted([r for r in raw["paths"] if r["task"]==j and r["level"]==level],
                       key=lambda r:r["alpha"])
        b,c = group[0],group[-1]
        if not (b["matched"] and c["matched"]):
            continue
        row = dict(seed=seed,level=level,task=j,baseline_change=b["old_change"],
                   corrected_change=c["old_change"],delta=c["old_change"]-b["old_change"],
                   old_pct_gap=c["old_acc_change"]-b["old_acc_change"],
                   new_pct_gap=c["current_pct"]-b["current_pct"],
                   gain_gap=b["current_ce"]-c["current_ce"],complete=int(all(r["matched"] for r in group)))
        assert abs(row["gain_gap"])<=2.e-5
        if row["complete"]:
            # The proxy and distance choices use no old validation labels.
            q = min(group,key=lambda r:r["proxy"])
            l = min(group,key=lambda r:r["movement2"])
            best = min(r["old_change"] for r in group)
            qa,qt = count_order(group,"proxy")
            la,lt = count_order(group,"movement2")
            row.update(proxy_choice=q["alpha"],distance_choice=l["alpha"],oracle=best,
                       proxy_regret=q["old_change"]-best,distance_regret=l["old_change"]-best,
                       regret_gap=q["old_change"]-l["old_change"],
                       proxy_vs_c=q["old_change"]-c["old_change"],distance_vs_c=l["old_change"]-c["old_change"],
                       proxy_correct=qa,proxy_pairs=qt,distance_correct=la,distance_pairs=lt)
        else:
            for k in ("proxy_choice","distance_choice","oracle","proxy_regret","distance_regret",
                      "regret_gap","proxy_vs_c","distance_vs_c","proxy_correct","proxy_pairs",
                      "distance_correct","distance_pairs"):
                row[k]=""
        comparisons.append(row)
    return comparisons



def decision(records,key):
    grouped = [[r[key] for r in records if r["seed"]==s and r[key]!=""] for s in SEEDS]
    coverage = [len(rows) for rows in grouped]
    values = [mean(rows) for rows in grouped if rows]
    difference = mean(values) if len(values)==len(SEEDS) else None
    wins = sum(v<0 for v in values)
    passes = min(coverage)>=7 and difference<0 and wins>=4
    return dict(coverage=coverage,mean=difference,negative=wins,passed=passes)


def main():
    data = {name:load(name) for name in NAMES}
    counts = {name:len(rows) for name,rows in data.items()}
    print(counts)
    assert [counts[k] for k in ("seeds","stages","trajectory","history","paths")]==[20,200,1300,90,1080]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for rows in data.values() for r in rows)
    scores,pairs,comparisons = {},[],[]
    memory = []
    for s in SEEDS:
        raw = {m:PREV["PRIOR"]["subset"](data,s,m) for m in MODES}
        for m in MODES:
            scores[s,m] = audit(s,m,raw[m])
        common(raw)
        memory.extend(r["history_bytes"]<=CAP and r["history_bytes"]<scores[s,"S"]["history_bytes"]
                      for r in raw["C"]["history"])
        for level in LEVELS:
            comparisons.extend(analyze(raw["C"],s,level))
        for left,right in PAIRS:
            gap = {k:scores[s,left][k]-scores[s,right][k] for k in KEYS}
            BASE["equal"](gap["final_pct"],gap["acquired_pct"]+gap["retention_pp"])
            pairs.append(dict(seed=s,left=left,right=right,**gap))
    assert len(memory)==45 and len(pairs)==20
    print("storage",sum(memory),len(memory),all(memory))
    for left,right in PAIRS:
        gaps = [r["final_pct"] for r in pairs if (r["left"],r["right"])==(left,right)]
        wins = sum(x>0 for x in gaps)
        print(left,right,mean(gaps),stdev(gaps),wins,
              mean(gaps)>0 and wins>=4 if left=="C" and right in ("S","F") else "descriptive")
    for level in LEVELS:
        rows = [r for r in comparisons if r["level"]==level]
        for key in ("delta","regret_gap"):
            print(level,key,decision(rows,key))
    summary = []
    for m in MODES:
        row = dict(arm=m)
        for k in [*KEYS,"fork_seconds","fork_peak_bytes","probe_seconds","probe_peak_bytes"]:
            values = [scores[s,m][k] for s in SEEDS]
            row[k],row[k+"_sd"] = mean(values),stdev(values)
        summary.append(row)
    save("summary",summary)
    save("pairs",pairs)
    fields = ("seed level task baseline_change corrected_change delta old_pct_gap new_pct_gap gain_gap "
              "complete proxy_choice distance_choice oracle proxy_regret distance_regret regret_gap "
              "proxy_vs_c distance_vs_c proxy_correct proxy_pairs distance_correct distance_pairs").split()
    save("matched",comparisons,fields)


if __name__=="__main__":
    main()
