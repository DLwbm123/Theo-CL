"""Read only published scalar tables. Recompute gates and paired estimates for 45/46."""
from collections import defaultdict
from csv import DictReader, DictWriter
from pathlib import Path
from statistics import mean
from sys import argv

HERE = Path(__file__).resolve().parent
FAMILIES = ("perm","split")
CORE = ("k0","k4","k10","auto")
LABELS = ("full","zero","mean","exact20","carry20",*CORE)


def read(path):
    with path.open() as f:
        return [{k:(v if k in ("arm","family") or not v else float(v))
                 for k,v in row.items()} for row in DictReader(f)]


def save(path, rows):
    with path.open("w",newline="") as f:
        w = DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def linear(num):
    root = HERE.parent/str(num)
    rows = read(root/"actions.csv")
    assert len(rows) == (3564 if num==45 else 1188)
    assert max(x["residual"] for x in rows) < 1.e-7
    assert min(x["extra"] for x in rows)>-1.e-7
    if num==45:
        assert max(abs(x["predicted"]-x["s"]) for x in rows)<1.e-7
        assert max(x["slots"] for x in rows if x["arm"] in CORE)<=2021
    else:
        assert min(x["train_gain"]-x["s"] for x in rows)>=-1.e-7
        assert max(x["kkt"] for x in rows)<1.e-7
    fields = ("extra","recovery","cross","direction","train_gain","eval_gain","eval_old","hit")
    out, pairs = [], []
    by = defaultdict(dict)
    for r in rows:
        key = (r["family"],r["s"],r["seed"],r["task"])
        assert r["arm"] not in by[key]
        by[key][r["arm"]] = r
    assert all(set(v)==set(LABELS) for v in by.values())
    for family in FAMILIES:
        for level in sorted(set(x["s"] for x in rows)):
            keys = sorted(k for k in by if k[:2]==(family,level))
            assert len(keys)==(96 if family=="perm" else 36)
            joint = [k for k in keys if all(by[k][m]["hit"] for m in CORE)]
            seeds = sorted({k[2] for k in joint})
            valid = len(joint) >= .75*len(keys) and len(seeds)==12
            def metric(arm, name, subset, seed):
                return mean(by[k][arm][name] for k in subset if k[2]==seed)
            summary = {}
            for m in LABELS:
                values = {name:mean(metric(m,name,keys,t) for t in range(52,64)) for name in fields}
                summary[m] = values["extra"]
                paired = (mean(metric(m,"matched",joint,t) for t in seeds)
                          if m in CORE and valid else "")
                out.append(dict(family=family,s=level,arm=m,n=len(keys),**values,
                                common=len(joint),common_seeds=len(seeds),matched_common=paired))
            if level==.02:
                best = min(CORE[:-1],key=summary.get)
                for s in range(52,64):
                    rec = {x:metric(x,"extra",keys,s) for x in CORE}
                    pairs.append(dict(family=family,seed=s,**rec,best_fixed=best,
                                      advantage=rec[best]-rec["auto"]))
                wins = sum(p["advantage"]>0 for p in pairs if p["family"]==family)
                diff = 1-summary["auto"]/summary[best]
                print(num,family,best,"improvement",round(100*diff,3),"wins",wins,
                      "gate",diff>=.10 and wins>=8, "matched",len(joint),len(seeds))
    save(root/"linear.csv",out)
    save(root/"allocation.csv",pairs)


def deep():
    seedrows = read(HERE/"seeds.csv")
    stages = read(HERE/"stages.csv")
    checks = read(HERE/"checks.csv")
    history = read(HERE/"history.csv")
    assert list(map(len,(seedrows,stages,checks,history)))==[18,90,90,72]
    old = read(HERE.parent/"43"/"checks.csv")
    old_seeds = read(HERE.parent/"43"/"seeds.csv")
    group = { (r["arm"],r["seed"]):r for r in seedrows+old_seeds if r["arm"] in "FMKRDSC" }
    assert len(group)==21
    for seed in (48,49,50):
        for m in "FMKRDS":
            sel = lambda table: sorted([v for v in table if v["seed"]==seed and v["arm"]==m],
                                       key=lambda row:row.get("task",row.get("after")))
            rows,steps,hist=map(sel,(checks,stages,history))
            assert [int(x["task"]) for x in rows]==list(range(1,6))
            assert [x["epochs"] for x in steps]==[16,8,8,8,8]
            assert [x["after"] for x in hist]==[1,2,3,4]
            assert all(1<=x["selected"]<=x["epochs"] for x in steps)
            assert abs(rows[0]["acquired_pct"]-next(x["acquired_pct"] for x in old
                       if x["arm"]=="C" and x["seed"]==seed and x["task"]==1)) < 1.e-7
            a = group[m,seed]
            for k in ("acquired_pct","final_pct"):
                assert abs(mean(r[k] for r in rows)-a[k])<1.e-7
            assert abs(a["bwt_pp"]-mean(r["final_pct"]-r["acquired_pct"] for r in rows[:-1]))<1.e-7
            if m in "MKRD":
                assert all(r["history_bytes"]==2674192 for r in hist)
    summary,pairs=[],[]
    for m in "FMKRDSC":
        items = [group[m,k] for k in (48,49,50)]
        info = {k:mean(x[k] for x in items) for k in
                ("final_pct","acquired_pct","gain_pp","bwt_pp","damage_ce")}
        summary.append(dict(arm=m,**info,history_mib=mean(x["history_bytes"] for x in items)/2**20,
                        state32_mib=mean(x["state32_bytes"] for x in items)/2**20 if m!="C" else "",
                        peak_mib=mean(x["peak_bytes"] for x in items)/2**20,
                        seconds_after_first=mean(x["train_s"]+x["write_s"] for x in items)
                        if m!="C" else ""))
        if m in "MKRD":
            for ref in ("F","M","S"):
                if m==ref:
                    continue
                for a in items:
                    b = group[ref,a["seed"]]
                    pairs.append(dict(arm=m,ref=ref,seed=a["seed"],
                                      **{k:a[k]-b[k] for k in info}))
    save(HERE/"summary.csv",summary)
    save(HERE/"pairs.csv",pairs)
    for r in summary:
        print(r["arm"],*[round(v,4) for v in tuple(r.values())[1:7]])
    vs = lambda m: [p for p in pairs if p["arm"]=="D" and p["ref"]==m]
    gate = (mean(p["final_pct"] for p in vs("F")) >= -.30-1.e-9 and
            mean(p["bwt_pp"] for p in vs("F")) >= -.30-1.e-9 and
            mean(p["final_pct"] for p in vs("M"))>1.e-9 and
            sum(p["final_pct"]>1.e-9 for p in vs("M"))>=2)
    print("D gate",gate)


if __name__ == "__main__":
    linear(45)
    linear(46)
    if "--linear" not in argv:
        deep()
