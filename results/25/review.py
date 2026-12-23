"""Validate acquisition, final accuracy and forgetting for every matched seed."""
import csv
import math
from pathlib import Path
from statistics import mean, stdev

D = Path(__file__).resolve().parent
SEEDS = range(3, 8)
ARMS = ("turn", "joint2", "start", "one", "ridge", "scaled", "gpm", "sgd")
GROUPS = {"25":ARMS[4:], "24":("turn","start","one"), "23":("joint2",)}
KEYS = ("final_pct","acquired_pct","gain_pp","old_pct","new_pct","forgetting_pp","bwt_pp",
        "old_loss","acquired_loss","mean_damage","worst_damage","seconds")


def load(folder, name, keys):
    records = {}
    with (D.parent/folder/(name+".csv")).open() as f:
        for row in csv.DictReader(f):
            if row["arm"] not in GROUPS[folder]:
                continue
            d = {k:(v if k=="arm" else float(v)) for k,v in row.items() if v}
            assert all(math.isfinite(v) for k,v in d.items() if k!="arm")
            key = tuple(d[k] for k in keys.split())
            assert key not in records and d["seed"] in SEEDS
            records[key] = d
    return records


def write(name, data):
    with (D/(name+".csv")).open("w",newline="") as f:
        out = csv.DictWriter(f, data[0].keys())
        out.writeheader()
        out.writerows(data)


def check(a,b):
    if abs(a-b) > 1e-9:
        raise ValueError((a,b))


def main():
    score, stages, rows = {}, {}, {}
    for n in GROUPS:
        score.update(load(n,"seeds","seed arm"))
        stages.update(load(n,"stages","seed arm after"))
        rows.update(load(n,"trajectory","seed arm after task"))
    assert (len(score),len(stages),len(rows)) == (40,400,2200)
    combined = []
    for arm in ARMS:
        for s in SEEDS:
            raw = score[s,arm]
            for k in ("pre_loss","pre_pct","accuracy_pct","loss"):
                check(rows[s,arm,1,1][k],rows[s,"turn",1,1][k])
            learned = [rows[s,arm,t,t] for t in range(1,11)]
            end = [rows[s,arm,10,j] for j in range(1,11)]
            peak = [max(rows[s,arm,t,j]["accuracy_pct"] for t in range(j,10)) for j in range(1,10)]
            for j in range(1,11):
                for t in range(j,11):
                    r = rows[s,arm,t,j]
                    check(r["change"],r["loss"]-learned[j-1]["loss"])
                    check(r["pre_pct"],learned[j-1]["pre_pct"])
            values = dict(seed=s,arm=arm,final_pct=mean(x["accuracy_pct"] for x in end),
                acquired_pct=mean(x["accuracy_pct"] for x in learned),
                gain_pp=mean(x["accuracy_pct"]-x["pre_pct"] for x in learned),
                old_pct=mean(x["accuracy_pct"] for x in end[:-1]),new_pct=end[-1]["accuracy_pct"],
                forgetting_pp=mean(v-y["accuracy_pct"] for v,y in zip(peak,end)),
                bwt_pp=mean(x["accuracy_pct"]-y["accuracy_pct"] for x,y in zip(end[:-1],learned)),
                old_loss=mean(x["loss"] for x in end[:-1]),acquired_loss=mean(x["loss"] for x in learned[:-1]),
                mean_damage=mean(x["change"] for x in end[:-1]),worst_damage=max(x["change"] for x in end[:-1]),
                seconds=sum(stages[s,arm,t]["seconds"] for t in range(1,11)))
            for k in KEYS:
                check(raw[k],values[k])
            combined.append(values)
    write("matched",combined)
    summary = []
    for arm in ARMS:
        r = dict(arm=arm)
        for k in KEYS:
            vals = [score[s,arm][k] for s in SEEDS]
            r[k],r[k+"_sd"] = mean(vals),stdev(vals)
        summary.append(r)
        print(arm,*(round(r[k],5) for k in ("final_pct","final_pct_sd","acquired_pct","forgetting_pp","seconds")))
    write("summary",summary)
    pairs = []
    aggregate = []
    for arm in ARMS[1:]:
        group = []
        for s in SEEDS:
            group.append(dict(seed=s,left="turn",right=arm,**{
                k:score[s,"turn"][k]-score[s,arm][k] for k in KEYS}))
        pairs.extend(group)
        a = dict(right=arm)
        for k in KEYS:
            seq = [r[k] for r in group]
            a[k] = mean(seq)
            a[k+"_sd"] = stdev(seq)
            a[k+"_higher"] = sum(v>1e-10 for v in seq)
            a[k+"_lower"] = sum(v< -1e-10 for v in seq)
        aggregate.append(a)
    write("pairs",pairs)
    write("contrasts",aggregate)


if __name__=="__main__":
    main()
