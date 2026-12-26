"""Reconstruct paired tests of the training-time curvature intervention."""
from math import isfinite
from pathlib import Path
import csv
import runpy
from statistics import mean,stdev

D = Path(__file__).resolve().parent
A = runpy.run_path(str(D.parent/"34"/"review.py"))
F = runpy.run_path(str(D.parent/"33"/"review.py"))
equal = A["BASE"]["equal"]
SEEDS = (43,44,45,46,47)
MODES = ("C","R","F","S")
TABLES = ("seeds","stages","trajectory","updates","history","checks")
PAIRS = (("C","R"),("C","F"),("C","S"),("R","F"))
KEYS = ("final_pct","acquired_pct","before_pct","gain_pp","retention_pp","forgetting_pp",
        "old_pct","bwt_pp","old_ce","damaged_ce","seconds","history_mib","peak_mib",
        "check_acquired","check_final","check_retention")


def load(name):
    with (D/(name+".csv")).open() as src:
        return [{k:v if k in ("arm","ranks","code") else float(v)
                 for k,v in r.items() if v!="" or k=="ranks"} for r in csv.DictReader(src)]


def save(name,rows):
    with (D/(name+".csv")).open("w",newline="") as dst:
        out = csv.DictWriter(dst,list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def audit(seed,mode,raw):
    assert all((r["seed"],r["arm"])==(seed,mode) for rows in raw.values() for r in rows)
    assert all(isfinite(x) for rows in raw.values() for r in rows
               for x in r.values() if isinstance(x,(int,float)))
    mapped = "C" if mode=="R" else mode
    tmp = {k:[dict(r,arm=mapped) for r in raw[k]] for k in TABLES[:-1]}
    score = (A if mapped=="C" else F)["audit"](seed,mapped,tmp)
    score["arm"] = mode
    tr = {(r["after"],r["task"]):r["loss"] for r in raw["trajectory"]}
    score["hurt"] = sum(tr[10,j]>tr[j,j] for j in range(1,10))
    checks = raw["checks"]
    assert [r["task"] for r in checks]==list(range(1,11))
    for tag in ("learned","final"):
        assert all(0<=x[tag+"_pct"]<=100 and x[tag+"_ce"]>=0 for x in checks)
    for k in ("pct","ce"):
        equal(checks[-1]["learned_"+k],checks[-1]["final_"+k])
    score.update(check_acquired=mean(x["learned_pct"] for x in checks),
                 check_final=mean(x["final_pct"] for x in checks),
                 check_retention=mean(x["final_pct"]-x["learned_pct"] for x in checks))
    return score


def main():
    data = {k:load(k) for k in TABLES}
    print({k:len(rows) for k,rows in data.items()})
    assert [len(data[k]) for k in TABLES if k!="updates"]==[20,200,1300,135,200]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for rows in data.values() for r in rows)
    summary,pairs = [],[]
    for s in SEEDS:
        raw = {m:{k:[r for r in v if r["seed"]==s and r["arm"]==m] for k,v in data.items()}
               for m in MODES}
        scores = {m:audit(s,m,raw[m]) for m in MODES}
        summary.extend(scores.values())
        for m in ("R","F","S"):
            marker = F["PREV"]["markers"]
            for x,y in zip(marker(raw[m],1),marker(raw["C"],1),strict=True):
                equal(x,y)
            equal(raw[m]["checks"][0]["learned_pct"],raw["C"]["checks"][0]["learned_pct"])
        for m in ("R","F"):
            equal(raw[m]["history"][0]["inverse_rms"],raw["C"]["history"][0]["inverse_rms"])
        for m,n in PAIRS:
            gap = {k:scores[m][k]-scores[n][k] for k in KEYS}
            equal(gap["final_pct"],gap["acquired_pct"]+gap["retention_pp"])
            pairs.append(dict(seed=s,left=m,right=n,**gap))
    save("summary",summary)
    save("pairs",pairs)
    for m,n in PAIRS:
        for k in ("final_pct","retention_pp"):
            vals = [r[k] for r in pairs if (r["left"],r["right"])==(m,n)]
            wins = sum(x>1.e-9 for x in vals)
            print(m,n,k,mean(vals),stdev(vals),wins,mean(vals)>0 and wins>=4)


if __name__=="__main__":
    main()
