"""Recompute study 49 from six private scalar records or the public CSVs."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
SEEDS = (70,71,72)
KEYS = [(s,r) for s in SEEDS for r in (0,1)]
TABLES = ("seeds","stages","history","orders","checks","trajectory","updates","probes")
FIELDS = ("joint_ce","old_ce","new_ce","joint_pct","old_pct","new_pct")
STRINGS = {"candidate","arm","classes","dual_code","code"}


def read(path):
    with path.open(newline="") as f:
        return [{k:v if k in STRINGS else float(v) for k,v in row.items()}
                for row in csv.DictReader(f)]


def save(path, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    tmp = path.with_suffix(".part")
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=columns,lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load(root):
    if root is None:
        return {t:read(HERE/(t+".csv")) for t in TABLES}
    raw = {t:[] for t in TABLES}
    for slot,key in enumerate(KEYS):
        data = json.loads((root/str(slot)/"record.json").read_text())
        assert set(data) == set(TABLES)
        for table,rows in data.items():
            assert all((r["seed"],r["reverse"])==key for r in rows)
            raw[table].extend(rows)
    return raw


def index(rows, *fields):
    keyed = {tuple(int(row[f]) for f in fields):row for row in rows}
    assert len(keyed)==len(rows)
    return keyed


def run_metrics(rows):
    values = index(rows,"after","task")
    assert len(values)==65
    def acc(i,j):
        return values[i,j]["accuracy_pct"]
    last = mean(acc(10,i) for i in range(1,11))
    acq = mean(acc(i,i) for i in range(1,11))
    gain = mean(acc(i,i)-acc(i-1,i) for i in range(1,11))
    bwt = mean(acc(10,i)-acc(i,i) for i in range(1,10))
    ce = mean(values[10,i]["loss"]-values[i,i]["loss"] for i in range(1,10))
    assert isclose(last,acq+.9*bwt,abs_tol=1e-9)
    return dict(final_pct=last,acquired_pct=acq,bwt_pp=bwt,gain_pp=gain,damaged_ce=ce)


def observations(data):
    groups = {k:defaultdict(list) for k in KEYS}
    for t,rows in data.items():
        for row in rows:
            assert row["arm"]=="R" and all(isfinite(v) for v in row.values()
                                          if isinstance(v,(float,int)))
            groups[int(row["seed"]),int(row["reverse"])][t].append(row)
    scores, points = [], []
    for s,r in KEYS:
        g = groups[s,r]
        assert len(g["seeds"])==1 and len(g["history"])==9
        assert all(x["after"]==i and x["history_bytes"]>0
                   for i,x in enumerate(g["history"],1))
        order = g["orders"]
        assert len(order)==10 and all(int(x["task"])==j for j,x in enumerate(order,1))
        assert sorted(int(c) for x in order for c in x["classes"].split("/"))==list(range(100))
        assert [x["classes"] for x in order]==[x["classes"] for x in groups[s,1-r]["orders"][::-1]]
        stages = index(g["stages"],"after")
        assert set(stages)=={(t,) for t in range(1,11)}
        for split,name in (("check","checks"),("test","trajectory")):
            metrics = run_metrics(g[name])
            if split=="test":
                assert all(abs(a-g["seeds"][0][k])<1e-8 for k,a in metrics.items())
            scores.append(dict(seed=s,reverse=r,split=split,**metrics))

        updates = index(g["updates"],"task","epoch")
        locations = defaultdict(dict)
        for row in g["probes"]:
            point = int(row["task"]),int(row["epoch"])
            assert row["candidate"] not in locations[point]
            locations[point][row["candidate"]]=row
        assert len(updates)==g["seeds"][0]["corrections"]
        assert len(updates)==sum(v["corrections"] for v in stages.values())
        expected = set()
        for (task,),stage in stages.items():
            assert 1<=stage["selection"]<=stage["epochs"]<=200
            if task==1:
                continue
            assert all((task,e) in updates for e in range(1,int(stage["epochs"])+1))
            expected.update((task,e) for e in (1,10) if stage["epochs"]>=e)
        assert set(locations)==expected
        for (task,epoch),rows in sorted(locations.items()):
            ref = rows["one"]
            assert {"zero","half","one","two","dual"} <= set(rows)
            assert rows["zero"]["q"]==0 and rows["zero"]["length"]==0
            assert all(abs(ref[k]-updates[task,epoch][v])<1e-8
                       for k,v in [("first","first"),("second","second"),
                                   ("length","length"),("q","q_final")])
            m = task-1
            for k,row in rows.items():
                assert row["restored"]==1
                for f in ("ce","pct"):
                    assert abs(task*row["joint_"+f]-m*row["old_"+f]-row["new_"+f])<1e-9
            first = -m*ref["q"]-(ref["first"]+ref["second"])/2
            second = -m*ref["q_increment"]-ref["ce_increment"]
            assert abs(first-ref["price_one"])<1e-8 and abs(second-ref["price_two"])<1e-10
            assert abs(ref["ce_increment"]-sum(rows["two"][k]-ref[k]
                                               for k in ("first","second"))/2)<1e-7
            z = min(-ref["q"],-rows["dual"]["q"])
            matched = z>0 and all(abs(rows[k]["q"]+z)<=max(1e-9,z*.005)
                                  for k in ("dual_equal","ray_equal"))
            assert abs(z-ref["target"])<1e-10 and matched==bool(ref["matched"])
            # All decisions depend exclusively on the candidate's training-side quantities.
            rows["gate1"] = rows["one"] if ref["price_one"]>0 else rows["zero"]
            rows["gate2"] = rows["two"] if ref["price_two"]>0 else rows["one"]
            points.append((dict(seed=s,reverse=r,task=task,epoch=epoch,
                                selected=int(epoch<=stages[task,]["selection"]),
                                take1=int(ref["price_one"]>0),take2=int(ref["price_two"]>0),
                                matched=int(matched)),rows))
    return scores,points

# A negative CE contrast favours the left action. For accuracy a positive value wins.
CONTRASTS = [("gate2","one"),("gate2","two"),("two","one"),
             ("gate1","zero"),("gate1","one"),("half","zero"),("one","zero"),
             ("half","one"),("dual","one"),("dual_equal","ray_equal")]


def paired(points):
    outputs = []
    for left,right in CONTRASTS:
        for info,rows in points:
            if left=="dual_equal" and not info["matched"]:
                continue
            a,b = rows[left],rows[right]
            delta = {k:a[k]-b[k] for k in FIELDS}
            outputs.append(dict(**info,contrast=left+"-"+right,**delta))
    return outputs


def strata(point):
    yield "all"
    yield "epoch_"+str(point["epoch"])
    yield ("tasks_2_3" if point["task"]<=3 else
           "tasks_4_8" if point["task"]<=8 else "tasks_9_10")


def summarize(pairs):
    by_run = defaultdict(list)
    for row in pairs:
        for group in strata(row):
            by_run[row["contrast"],group,row["seed"],row["reverse"]].append(row)
    by_seed = defaultdict(list)
    for (name,group,s,r),values in by_run.items():
        by_seed[name,group,s].append(dict(reverse=r,n=len(values),
                                          **{f:mean(v[f] for v in values) for f in FIELDS}))
    per_seed = []
    pooled = defaultdict(list)
    for (name,group,s),runs in sorted(by_seed.items()):
        if len(runs)!=2:  # Unpaired locations can only arise from unavailable diagnostics.
            continue
        row = dict(contrast=name,scope=group,seed=s,n=sum(x["n"] for x in runs),
                   **{f:mean(v[f] for v in runs) for f in FIELDS})
        per_seed.append(row)
        pooled[name,group].append(row)
    results = []
    for (name,group),seeds in sorted(pooled.items()):
        avg = {f:mean(r[f] for r in seeds) for f in FIELDS}
        row = dict(contrast=name,scope=group,seeds=len(seeds),n=sum(r["n"] for r in seeds),
                   **avg,negative=sum(r["joint_ce"]<0 for r in seeds))
        if len(seeds)==3:
            radius = 4.30265273*stdev(r["joint_ce"] for r in seeds)/sqrt(3)
            row.update(low=avg["joint_ce"]-radius,high=avg["joint_ce"]+radius)
        results.append(row)
    return per_seed,results


def screening(points):
    """Diagnostic 2x2 counts. A tie means no strict benefit over stopping."""
    groups = defaultdict(list)
    for info,rows in points:
        for group in strata(info):
            for step,control,moved in [(1,"zero","one"),(2,"one","two")]:
                proceed = info["take"+str(step)]
                change = rows[moved]["joint_ce"]-rows[control]["joint_ce"]
                groups[step,group].append((proceed,change))
    table = []
    for (step,group),items in sorted(groups.items()):
        cm = Counter((bool(take),v<0) for take,v in items)
        table.append(dict(step=step,scope=group,n=len(items),
                          take_better=cm[True,True],take_other=cm[True,False],
                          stop_better=cm[False,False],stop_missed=cm[False,True],
                          ties=sum(v==0 for take,v in items),
                          # Net CE change for this action at the accepted vs skipped locations.
                          take_delta=mean(v for take,v in items if take)
                          if any(take for take,v in items) else "",
                          skip_delta=mean(v for take,v in items if not take)
                          if any(not take for take,v in items) else ""))
    return table


def decomposition(points):
    """Post-hoc accounting of the second-step decision. No policy is changed."""
    grouped = defaultdict(list)
    for info,rows in points:
        t = info["task"]
        a,b = rows["one"],rows["two"]
        proxy = -(t-1)*a["q_increment"]/t
        train = a["ce_increment"]/t
        old = (t-1)*(a["old_ce"]-b["old_ce"])/t
        new = (b["new_ce"]-a["new_ce"])/t
        assert abs(old-new-(a["joint_ce"]-b["joint_ce"]))<1e-10
        assert abs(proxy-train-a["price_two"]/t)<1e-10
        parts = dict(proxy_gain=proxy,train_cost=train,old_gain=old,new_cost=new,
                     predicted=proxy-train,observed=old-new,
                     old_gap=old-proxy,current_gap=train-new)
        grouped["take" if info["take2"] else "stop"].append(parts)
        grouped["all"].append(parts)
    return [dict(group=group,n=len(records),
                 **{k:mean(v[k] for v in records) for k in records[0]})
            for group,records in grouped.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,help="parent folder of the six scalar outputs")
    parser.add_argument("--out",type=Path,default=HERE)
    args = parser.parse_args()
    raw = load(args.raw)
    scores,points = observations(raw)
    pairs = paired(points)
    seeds,results = summarize(pairs)
    screen = screening(points)
    tables = dict(scores=scores,points=pairs,paired=seeds,contrasts=results,decisions=screen,
                  breakdown=decomposition(points))
    if args.raw is not None:
        tables.update(raw)
    args.out.mkdir(exist_ok=True,parents=True)
    for name,table in tables.items():
        save(args.out/(name+".csv"),table)
    print("runs",len(scores)//2,"anchors",len(points),"matched",
          sum(p["matched"] for p,rows in points))
    primary = []
    for row in results:
        if row["scope"]!="all":
            continue
        print(row["contrast"],*[f"{row[f]:+.8f}" for f in FIELDS],row["negative"])
        if row["contrast"] in ("gate2-one","gate2-two"):
            assert row["seeds"]==3
            primary.append(row["joint_ce"]<0 and row["negative"]>=2)
    assert len(primary)==2
    print("advance adaptive second step:",all(primary))
    for split in ("check","test"):
        values = [x for x in scores if x["split"]==split]
        print(split,*(round(mean(x[k] for x in values),5) for k in
                      ("final_pct","acquired_pct","bwt_pp","gain_pp")))


if __name__=="__main__":
    main()
