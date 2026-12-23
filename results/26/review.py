"""Audit the ten-task CIFAR-100 curves, correction decisions and paired contrasts."""
import csv
import math
import statistics as stats
from pathlib import Path

D = Path(__file__).resolve().parent
ARMS = ("gpm", "turn", "sgp", "sgp05", "ridge", "joint2", "sgd")
SEEDS = (0, 1, 2)


def load(stem, keys, directory=D):
    table = {}
    with (directory/(stem+".csv")).open() as f:
        for row in csv.DictReader(f):
            r = {k:v if k in ("arm","ranks","code") else float(v) for k,v in row.items()}
            ident = tuple(r[k] for k in keys.split())
            assert ident not in table and r["seed"] in SEEDS and r["arm"] in ARMS
            assert all(math.isfinite(v) for v in r.values() if isinstance(v,float))
            table[ident] = r
    return table


def save(name, rows):
    with (D/(name+".csv")).open("w",newline="") as f:
        out=csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def equal(x,y):
    if abs(x-y)>1e-8:
        raise ValueError((x,y))


def audit(seeds, tr, stages, events, *, seed_ids=SEEDS, arms=ARMS):
    """Recompute every reported metric for a complete panel or one matched run."""
    assert set(seeds) == {(s, a) for s in seed_ids for a in arms}
    assert len(tr) == 65*len(seeds) and len(stages) == 10*len(seeds)
    checked = 0
    for s in seed_ids:
        for a in arms:
            metric = seeds[s,a]
            def acc(i,j):
                return tr[s,a,i,j]["accuracy_pct"]
            def ce(i,j):
                return tr[s,a,i,j]["loss"]
            for j in range(1,11):
                for i in range(j-1,11):
                    assert 0<=acc(i,j)<=100 and ce(i,j)>=0
                    equal(10*acc(i,j),round(10*acc(i,j)))
                row=stages[s,a,j]
                assert 1<=row["selection"]<=row["epochs"]<=200
                assert row["fit_seconds"]>=row["correction_seconds"]>=0
                assert row["memory_seconds"]>=0 and 0<=row["validation_pct"]<=100
                if j==1 and a!="sgp05" and "gpm" in arms:
                    for k in ("accuracy_pct","loss"):
                        equal(tr[s,a,1,1][k],tr[s,"gpm",1,1][k])
                    for k in ("epochs","selection","validation_loss","validation_pct"):
                        equal(row[k],stages[s,"gpm",1][k])
                n = int(row["epochs"]) if a in ("turn","joint2") and j>1 else 0
                decisions=[events[s,a,j,i] for i in range(1,n+1)]
                checked += n
                equal(n,row["corrections"])
                equal(sum(x["reference"] for x in decisions),row["accepted"])
                equal(sum(x["rotated"] for x in decisions),row["rotated"])
                equal(sum(x["rotated"] for x in decisions[:int(row["selection"])]),row["kept_rotations"])
                for v in decisions:
                    assert 0<=v["rotated"]<=v["reference"]<=1 and v["tries"] in range(4)
                    assert v["kkt"]<=1e-8 and v["stationary"]<=1e-8
                    if v["reference"]:
                        assert 0<v["length"]<=.03+1e-7 and v["q_final"]<=v["q_reference"]<0
                        assert max(abs(v["first"]),v["second"])<=1e-6
                    if v["rotated"]:
                        assert a=="turn" and v["code"]=="turn" and v["tries"]>=1
                        assert v["q_final"]<v["q_reference"]
                        assert v["difference"]<=1e-7 and max(abs(v["match_a"]),abs(v["match_b"]))<=1e-6
                    else:
                        equal(v["q_final"],v["q_reference"])
            old = range(1,10)
            tasks = range(1,11)
            equal(metric["acquired_pct"],stats.mean(acc(j,j) for j in tasks))
            equal(metric["final_pct"],stats.mean(acc(10,j) for j in tasks))
            equal(metric["gain_pp"],stats.mean(acc(j,j)-acc(j-1,j) for j in tasks))
            equal(metric["last_pct"],acc(10,10))
            equal(metric["old_pct"],stats.mean(acc(10,j) for j in old))
            equal(metric["bwt_pp"],stats.mean(acc(10,j)-acc(j,j) for j in old))
            equal(metric["final_pct"],metric["acquired_pct"]+.9*metric["bwt_pp"])
            equal(metric["forgetting_pp"],stats.mean(max(acc(i,j) for i in range(j,10))-acc(10,j) for j in old))
            equal(metric["old_ce"],stats.mean(ce(10,j) for j in old))
            equal(metric["damaged_ce"],stats.mean(ce(10,j)-ce(j,j) for j in old))
            equal(metric["worst_ce"],max(ce(10,j)-ce(j,j) for j in old))
            equal(metric["seconds"],sum(stages[s,a,j]["fit_seconds"]+stages[s,a,j]["memory_seconds"] for j in tasks))
            for k in ("epochs","correction_seconds","corrections","accepted","rotated","kept_rotations"):
                equal(metric[k],sum(stages[s,a,j][k] for j in tasks))
    assert checked==len(events)
    return checked


def main():
    seeds = load("seeds","seed arm")
    tr = load("trajectory","seed arm after task")
    stages = load("stages","seed arm after")
    events = load("updates","seed arm task epoch")
    checked = audit(seeds, tr, stages, events)
    for (s, a), values in seeds.items():
        values["before_pct"] = stats.mean(tr[s,a,j-1,j]["accuracy_pct"] for j in range(1,11))
        values["retention_pp"] = .9*values["bwt_pp"]
        equal(values["acquired_pct"],values["before_pct"]+values["gain_pp"])
    keys=[k for k in next(iter(seeds.values())) if k not in ("arm","seed")]
    summary=[]
    for arm in ARMS:
        v=dict(arm=arm)
        for k in keys:
            values=[seeds[s,arm][k] for s in SEEDS]
            v[k],v[k+"_sd"]=stats.mean(values),stats.stdev(values)
        summary.append(v)
    pairs=[]
    for left, right in ([("turn",a) for a in ARMS if a!="turn"]+[("joint2","ridge")]):
        for s in SEEDS:
            pairs.append(dict(left=left,right=right,seed=s,**{
                k:seeds[s,left][k]-seeds[s,right][k] for k in keys}))
    save("summary",summary)
    save("pairs",pairs)
    print("verified",len(seeds),len(stages),len(tr),checked)


if __name__=="__main__":
    main()
