"""Audit scalar records without running training, then summarize paired forecasts."""
import csv
from itertools import combinations, product
from math import isfinite
from pathlib import Path
from statistics import mean,stdev

D = Path(__file__).resolve().parent
SEEDS = tuple(range(40,52))
ORIGINS = ("pooled","recent")
LEVELS = (.001,.002,.005,.01,.02,.04,.08,.16)
RULES = ("GPM","SGP","OWM","SC-GPM","raw")
ALL = RULES+("full","center")
CODES = ("pred_old","no_slope","distance2")


def read(stem):
    with (D/(stem+".csv")).open() as f:
        for row in csv.DictReader(f):
            r = {k:v if k in ("origin","rule","left","right") else float(v) if v else None for k,v in row.items()}
            assert all(isfinite(v) for v in r.values() if isinstance(v,float))
            yield r


def save(name,rows):
    with (D/(name+".csv")).open("w",newline="") as f:
        out = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def avg(values):
    a = [v for v in values if v is not None]
    return mean(a) if a else None


def key(r):
    return tuple(r[k] for k in ("seed","origin","task","level"))


def audit():
    f,actions = list(read("fronts")),list(read("actions"))
    panel = {key(r):r for r in f}
    rows = {(key(r),r["rule"]):r for r in actions}
    assert len(f)==len(panel)==1728 and len(actions)==len(rows)==12096
    for s,o,t in product(SEEDS,ORIGINS,range(2,11)):
        before = {}
        for a in LEVELS:
            k = (s,o,t,a)
            v = panel[k]
            if t==2:
                assert all(abs(v[j]-panel[s,"pooled",t,a][j])<1e-8 for j in v
                           if isinstance(v[j],float))
            if o=="pooled" or t==2:
                assert v["slope"]<1.e-9
                if v["train_minimum"] is not None:
                    assert abs(v["train_minimum"]-v["zero_minimum"])<1.e-8
            assert 0<=v["hard_train"]<=v["max_train"]+1.e-9
            assert 0<=v["hard_eval"]<=v["max_eval"]+1.e-9
            for name in ("train","zero","eval"):
                cap = v["max_eval" if name=="eval" else "max_train"]
                low = v[name+"_minimum"]
                assert (low is not None)==(cap>=a)
                if low is not None:
                    assert v[name+"_gain"]>=a-1.e-8 and v[name+"_kkt"]<1.e-8
                    assert v[name+"_price"]>=0 and low>=before.get(name,low)-1.e-9
                    before[name] = low
            for mode in ALL:
                r = rows[k,mode]
                if mode=="GPM":
                    assert r["train_limit"]<=v["hard_train"]+1.e-9
                    assert r["eval_limit"]<=v["hard_eval"]+1.e-9
                for side,label in (("train","pred"),("eval","matched")):
                    hit = r[side+"_hit"]
                    assert hit==int(r[side+"_limit"]>=a-1.e-12)
                    assert (r[label+"_gain"] is not None)==(r[label+"_old"] is not None)==bool(hit)
                    if hit:
                        assert abs(r[label+"_gain"]-a)<1.e-9 and r[side+"_identity"]<1.e-8
                        assert r[label+"_old"]>=v[side+"_minimum"]-1.e-8
                if r["eval_hit"]:
                    assert abs(r["extra"]-r["matched_old"]+v["eval_minimum"])<1.e-9
                if r["direct_error"] is not None:
                    assert r["direct_error"]<1.e-9
                if mode=="full" and a==.02 and r["eval_hit"]:
                    assert r["direct_error"] is not None
                for j in ("new_pct","old_pct"):
                    assert 0<=r["start_"+j]<=100
                    for side,prefix in (("train","raw"),("eval","same")):
                        value = r[prefix+"_"+j]
                        assert (value is not None)==bool(r[side+"_hit"])
                        assert value is None or 0<=value<=100
    for j,group in (("train_kkt",f),("eval_kkt",f),("zero_kkt",f),
                    ("direct_error",actions),("train_identity",actions),("eval_identity",actions)):
        vals = [r[j] for r in group if r[j] is not None]
        print(j,len(vals),max(vals,default=None))
    print("match",max(abs(r["matched_gain"]-r["level"]) for r in actions if r["eval_hit"]))
    return panel,rows


def sign(x):
    return 0 if abs(x)<1.e-12 else 1 if x>0 else -1


def rank(group):
    available = [group[m] for m in RULES if group[m]["train_hit"] and group[m]["eval_hit"]]
    pairs = [(a,b) for a,b in combinations(available,2) if sign(a["matched_old"]-b["matched_old"])]
    record = {"pairs":len(pairs),"best":None}
    if pairs:
        record["best"] = min(a["matched_old"] for a in available)
    for j in CODES:
        record[j+"_order"] = avg(.5+.5*sign(a[j]-b[j])*sign(a["matched_old"]-b["matched_old"])
                                  for a,b in pairs)
        picked = min(available,key=lambda r:r[j]) if pairs else None
        record[j+"_regret"] = picked["matched_old"]-record["best"] if pairs else None
    return record


def summarize(panel,rows):
    by_seed,paired,curves = [],[],[]
    for s,o,a in product(SEEDS,ORIGINS,LEVELS):
        desc = dict(seed=s,origin=o,level=a)
        keys = [(s,o,t,a) for t in range(3,11)]
        fs = [panel[k] for k in keys]
        groups = [{m:rows[k,m] for m in ALL} for k in keys]
        fronts = [v for v in fs if v["train_minimum"] is not None and v["eval_minimum"] is not None]
        hits = [(v["hard_train"]>=a,v["hard_eval"]>=a) for v in fs]
        order = [rank(g) for g in groups]
        row = dict(**desc,n=len(fronts),rank_n=sum(r["pairs"]>0 for r in order),
                   pair_n=sum(r["pairs"] for r in order),
                   mae=avg(abs(v["train_minimum"]-v["eval_minimum"]) for v in fronts),
                   centered_mae=avg(abs(v["zero_minimum"]-v["eval_minimum"]) for v in fronts),
                   yes_yes=hits.count((True,True)),yes_no=hits.count((True,False)),
                   no_yes=hits.count((False,True)),no_no=hits.count((False,False)),
                   capacity_hit=mean(i==j for i,j in hits))
        for j in ("train_minimum","zero_minimum","eval_minimum","unscaled_old","unscaled_gain"):
            row[j] = avg(v[j] for v in fronts)
        for j in order[0]:
            if j!="pairs":
                row[j] = avg(r[j] for r in order)
        by_seed.append(row)
        for left,right in combinations(ALL,2):
            pairs = [(g[left],g[right]) for g in groups if g[left]["eval_hit"] and g[right]["eval_hit"]]
            valid = [(l,r) for l,r in pairs if l["train_hit"] and r["train_hit"]]
            non_tied = [(l,r) for l,r in valid if sign(l["matched_old"]-r["matched_old"])]
            item = dict(**desc,left=left,right=right,n=len(pairs),joint=len(valid),distinct=len(non_tied),
                        old_gap=avg(l["matched_old"]-r["matched_old"] for l,r in pairs),
                        new_pp=avg(l["same_new_pct"]-r["same_new_pct"] for l,r in pairs),
                        old_pp=avg(l["same_old_pct"]-r["same_old_pct"] for l,r in pairs),
                        pred_gap=avg(l["pred_old"]-r["pred_old"] for l,r in valid),
                        actual_gap=avg(l["matched_old"]-r["matched_old"] for l,r in valid))
            for j in CODES:
                item[j+"_order"] = avg(.5+.5*sign(l[j]-r[j])*sign(l["matched_old"]-r["matched_old"])
                                       for l,r in non_tied)
            paired.append(item)
        for m in ALL:
            group = [g[m] for g in groups]
            common = [r for r in group if r["train_hit"] and r["eval_hit"]]
            raw = [r for r in group if r["train_hit"]]
            same = [r for r in group if r["eval_hit"]]
            curves.append(dict(**desc,rule=m,train_n=len(raw),eval_n=len(same),joint=len(common),
                               pred=avg(r["pred_old"] for r in common),
                               measured=avg(r["matched_old"] for r in common),
                               extra=avg(r["extra"] for r in common),
                               positive=avg(int(r["matched_old"]>0) for r in same),
                               pred_mae=avg(abs(r["pred_old"]-r["matched_old"]) for r in common),
                               raw_gain=avg(r["raw_gain"] for r in raw),
                               raw_old=avg(r["raw_old"] for r in raw),
                               raw_new_pp=avg(r["raw_new_pct"]-r["start_new_pct"] for r in raw),
                               raw_old_pp=avg(r["raw_old_pct"]-r["start_old_pct"] for r in raw),
                               matched_new_pp=avg(r["same_new_pct"]-r["start_new_pct"] for r in same),
                               matched_old_pp=avg(r["same_old_pct"]-r["start_old_pct"] for r in same)))
    save("seeds",by_seed)
    save("pairs",paired)
    save("curves",curves)
    return by_seed


def judge(by_seed):
    summary = []
    for o,a in product(ORIGINS,LEVELS):
        data = [r for r in by_seed if r["origin"]==o and r["level"]==a]
        assert len(data)==12
        counts = ("n","rank_n","pair_n","yes_yes","yes_no","no_yes","no_no")
        report = dict(origin=o,level=a)
        for name in list(data[0])[3:]:
            values = [r[name] for r in data if r[name] is not None]
            report[name] = sum(values) if name in counts else avg(values)
        for field,rival,key in (("mae","centered_mae","value"),("distance2_order","pred_old_order","ordering")):
            gaps = [v[rival]-v[field] for v in data if v[field] is not None]
            report[key+"_wins"] = sum(sign(g)>0 for g in gaps)
            report[key+"_sd"] = stdev(gaps) if len(gaps)>1 else None
        report["min_n"] = min(v["n"] for v in data)
        report["min_rank_n"] = min(v["rank_n"] for v in data)
        report["value_pass"] = int(report["min_n"]>=6 and report["mae"]<report["centered_mae"]
                                   and report["value_wins"]>=10)
        report["order_pass"] = int(report["min_rank_n"]>=6 and report["pred_old_order"]>.5
                                   and report["pred_old_order"]>report["distance2_order"]
                                   and report["ordering_wins"]>=10)
        report["hard_pass"] = int(report["yes_yes"]+report["no_yes"]>=10
                                  and report["yes_no"]+report["no_no"]>=10 and report["capacity_hit"]>=.90)
        summary.append(report)
        if a==.02:
            print(report)
    save("summary",summary)



def extension():
    """Test a held-out ceiling on new permutations, without changing the first study."""
    all_rows = list(read("reach"))
    lookup = {(r["seed"],r["task"]):r for r in all_rows}
    assert len(lookup)==len(all_rows)==456
    summary,individual = [],[]
    for frac in (.1,.25,.5,.75,.9):
        results = []
        dims = {}
        for s in range(52,64):
            events = []
            free = 100
            for t in range(3,41):
                r = lookup[s,t]
                assert 0<=r["free"]<=free
                free = r["free"]
                for tag in ("train","eval"):
                    assert r[tag+"_error"]<1.e-8
                    assert 0<=r[tag+"_ray"]<=r[tag+"_space"]+1.e-9<=r[tag+"_all"]+2.e-9
                target = frac*r["train_all"]
                if r["eval_all"]<target:
                    continue
                pred = r["train_space"]>=target
                actual = r["eval_space"]>=target
                dim = free/100>=frac
                dims.setdefault(free,set()).add(actual)
                events.append(dict(yes_yes=pred and actual,yes_no=pred and not actual,
                                   no_yes=not pred and actual,no_no=not pred and not actual,
                                   missed_ray=actual and r["eval_ray"]<target,
                                   correct=actual==pred,rank_correct=actual==dim))
            assert events
            vals = {k:sum(e[k] for e in events) for k in events[0]}
            row = dict(seed=s,fraction=frac,n=len(events),**vals,
                       accuracy=vals["correct"]/len(events),rank_accuracy=vals["rank_correct"]/len(events))
            individual.append(row)
            results.append(row)
        item = dict(fraction=frac,min_n=min(r["n"] for r in results),
                    **{k:sum(r[k] for r in results) for k in ("n",*vals)},
                    accuracy=mean(r["accuracy"] for r in results),
                    rank_accuracy=mean(r["rank_accuracy"] for r in results),
                    wins=sum(r["accuracy"]>r["rank_accuracy"] for r in results),
                    mixed_ranks=sum(len(v)>1 for v in dims.values()),observed_ranks=len(dims))
        item["passed"] = int(item["min_n"]>=30 and min(item["yes_yes"]+item["no_yes"],
                             item["yes_no"]+item["no_no"])>=40 and item["accuracy"]>=.9
                             and item["accuracy"]>item["rank_accuracy"] and item["wins"]>=10)
        summary.append(item)
    print("long streams",summary[2])
    save("support",individual)
    save("capacity",summary)


def increments():
    """Exploratory, subtract the lowest measured threshold to expose marginal cost."""
    rows = list(read("fronts"))
    baseline = {key(r)[:3]:r for r in rows if r["level"]==.001}
    out = []
    for o,s in product(ORIGINS,LEVELS[1:]):
        sample = [r for r in rows if r["origin"]==o and r["level"]==s and r["task"]>=3]
        assert len(sample)==96
        diffs = {k:[r[k]-baseline[key(r)[:3]][k] for r in sample]
                 for k in ("train_minimum","zero_minimum","eval_minimum")}
        out.append(dict(origin=o,level=s,**{k:mean(arr) for k,arr in diffs.items()},
                        **{k+"_mae":mean(abs(a-b) for a,b in zip(vals,diffs["eval_minimum"],strict=True))
                           for k,vals in diffs.items() if k!="eval_minimum"}))
    save("increment",out)


if __name__=="__main__":
    judge(summarize(*audit()))
    increments()
    extension()
