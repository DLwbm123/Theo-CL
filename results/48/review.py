"""Rebuild study 48 results using scalar records. No training data or GPU."""
import argparse
import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
MODES = "FSCRN"
SEEDS = (67, 68, 69)
RAW = ("seeds","stages","history","updates","trajectory","checks","orders","probes")
KEYS = [(seed,rev,arm) for seed in SEEDS for rev in (0,1) for arm in MODES]
DIMS = (64,48,128,576,256,512,2048,1024,2048,2048)
PAIRS = ("CR","CN","CF","CS","RF","RN")
MEASURES = ("final","acquired","gain","bwt","ce_change","early","late_two",
            "late_five","late_acquired","late_gain","first_five","early_acquired")


def key(row):
    return row["seed"],row["reverse"],row["arm"]


def save(folder, name, data):
    cols = dict.fromkeys(k for r in data for k in r)
    path = folder / (name+".csv")
    tmp = path.with_suffix(".part")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=cols,lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def unpack(folder):
    tables = {name:[] for name in RAW}
    for k in KEYS:
        seed,rev,arm = k
        src = folder / str(SEEDS.index(seed)) / f"{rev}.{MODES.index(arm)}.json"
        data = json.loads(src.read_text())
        assert set(data)==set(RAW)
        for table in RAW:
            assert all(key(row)==k for row in data[table])
            tables[table].extend(data[table])
    return tables


def read(folder):
    def parse(r):
        return {k:(v if k in ("classes","arm","code","variant","ranks") else float(v))
                for k,v in r.items() if v!=""}
    tables = {}
    for which in RAW:
        with (folder / (which+".csv")).open() as f:
            tables[which]=[parse(r) for r in csv.DictReader(f)]
    return tables


def grouped(rows):
    d = defaultdict(list)
    for row in rows:
        assert key(row) in KEYS
        assert all(isfinite(v) for v in row.values() if isinstance(v,(int,float)))
        d[key(row)].append(row)
    return d


def index(rows, column, n):
    lookup = {r[column]:r for r in rows}
    assert len(rows)==n and set(lookup)==set(range(1,n+1))
    return lookup



def check_history(hist, mode):
    for r in hist.values():
        size = r["history_bytes"]
        if mode == "S":
            assert size == r["basis_bytes"]+sum(4*v*v for v in DIMS[1::2])
        elif mode == "N":
            assert size == r["precision_bytes"] + r["momentum_bytes"]
            assert r["kl_residual"]<1.e-9 and r["regularizer_bound"]<1.e-9
            assert r["precision_bytes"] == sum(8*v*v for v in DIMS)
            assert r["momentum_bytes"] == 25_997_312
        else:
            assert r["inverse_rms"] <= .01
            if mode=="F":
                assert size==11_686_624
            else:
                ranks = [int(r[f"rank_{i}"]) for i in range(10)]
                assert size==37_683_936+4*(10+sum(n*b for n,b in zip(DIMS,ranks)))
                assert size<=42_029_128 and r["trace_error"]<=1.e-5


def check_training(tables):
    groups={k:grouped(tables[k]) for k in RAW}
    info, orders, stages, hist = {},{},{},{}
    resources=[]
    for k in KEYS:
        s,v,m=k
        assert len(groups["seeds"][k])==1
        info[k]=r=groups["seeds"][k][0]
        orders[k]=o=index(groups["orders"][k],"task",10)
        stages[k]=stages0=index(groups["stages"][k],"after",10)
        hist[k]=h=index(groups["history"][k],"after",9)
        check_history(h,m)
        assert sorted(int(z) for x in o.values() for z in x["classes"].split("/"))==list(range(100))
        for t,order in o.items():
            assert len(order["classes"].split("/"))==10
            assert order["block"]==(11-t if v else t)
            st = stages0[t]
            assert 1<=st["selection"]<=st["epochs"]<=200 and st["initial_lr"]==.05
            assert st["corrections"]==(st["epochs"] if m in "CR" and t>1 else 0)
        actions=groups["updates"][k]
        assert len(actions)==r["corrections"]==sum(u["corrections"] for u in stages0.values())
        assert r["accepted"]==sum(x["reference"] for x in actions)
        assert {(a["task"],a["epoch"]) for a in actions}=={
            (i,e) for i,x in stages0.items() for e in range(1,int(x["corrections"])+1)}
        for x in actions:
            assert not x["rotated"]
            if x["reference"]:
                assert x["q_final"]<0 and x["length"]<=.030001
                if m=="C":
                    assert max(abs(x["first"]),x["second"])<=1e-6
        assert r["history_bytes"]==max(t["history_bytes"] for t in h.values())

        retained = [x for x in actions if x["epoch"]<=stages0[x["task"]]["selection"]]
        uncached=max(t.get("basis_bytes",t["history_bytes"]) for t in h.values())
        resources.append(dict(seed=s,reverse=v,arm=m,history_mib=r["history_bytes"]/2**20,
                              uncached_mib=uncached/2**20,peak_mib=r["peak_bytes"]/2**20,
                              fit_write_s=r["seconds"],wall_s=r["wall_seconds"],
                              probe_s=r["extra_seconds"],offline_s=r["measure_seconds"],
                              host_probe_mib=r["extra_host_bytes"]/2**20,
                              actions=len(actions),retained=len(retained),
                              retained_both=sum(max(abs(x["first"]),x["second"])<=1.e-6
                                                for x in retained)))
    for s,v,m in KEYS:
        for t in range(1,11):
            assert orders[s,v,m][t]["classes"]==orders[s,1-v,"C"][11-t]["classes"]
        if m!="N":
            for metric in ("epochs","selection","validation_loss","validation_pct"):
                assert stages[s,v,m][1][metric]==stages[s,v,"C"][1][metric]
    return groups,info,orders,resources


def score(rows):
    lookup={(r["after"],r["task"]):r for r in rows}
    assert len(lookup)==len(rows)==65
    assert set(lookup)=={(i,j) for i in range(11) for j in range(1,min(i+1,10)+1)}
    assert all(0<=r["accuracy_pct"]<=100 and r["loss"]>=0 for r in rows)
    pre=[lookup[i-1,i]["accuracy_pct"] for i in range(1,11)]
    a=[lookup[i,i]["accuracy_pct"] for i in range(1,11)]
    f=[lookup[10,i]["accuracy_pct"] for i in range(1,11)]
    b=mean(x-y for x,y in zip(f[:9],a[:9]))
    ce=mean(lookup[10,i]["loss"]-lookup[i,i]["loss"] for i in range(1,10))
    assert abs(mean(a)+.9*b-mean(f))<1e-8
    return (dict(final=mean(f),acquired=mean(a),gain=mean(a)-mean(pre),bwt=b,ce_change=ce,
                 early=mean(f[:2]),late_two=mean(f[-2:]),late_five=mean(f[5:]),
                 late_acquired=mean(a[5:]),late_gain=mean(a[5:])-mean(pre[5:]),
                 first_five=mean(f[:5]),early_acquired=mean(a[:2])),
            lookup)


def analyze(groups,info,orders,part):
    scores,points={},{}
    what="test" if part=="trajectory" else "check"
    for k in KEYS:
        scores[k],points[k]=score(groups[part][k])
        if what=="test":
            for field,ref in zip(MEASURES,("final_pct","acquired_pct","gain_pp","bwt_pp","damaged_ce")):
                assert abs(scores[k][field]-info[k][ref])<1.e-7
    for s,v,m in KEYS:
        for (j,t),row in points[s,v,m].items():
            if j==0 or (j==1 and m!="N"):
                other=points[s,v,"C"][j,t]
                assert row["accuracy_pct"]==other["accuracy_pct"] and abs(row["loss"]-other["loss"])<1e-7
    all_rows=[dict(split=what,seed=s,reverse=v,arm=m,**scores[s,v,m]) for s,v,m in KEYS]
    summary=[dict(split=what,arm=m,**{col:mean(scores[s,v,m][col] for s in SEEDS for v in (0,1))
             for col in MEASURES}) for m in MODES]

    paired,contrasts=[],[]
    for pair in PAIRS:
        a,b=pair
        for s in SEEDS:
            diffs={c:mean(scores[s,v,a][c]-scores[s,v,b][c] for v in (0,1)) for c in MEASURES}
            paired.append(dict(split=what,pair=pair,seed=s,**diffs))
        matched=[r for r in paired if r["pair"]==pair]
        mu={k:mean(r[k] for r in matched) for k in MEASURES}
        width=4.30265272991*stdev(r["final"] for r in matched)/(len(SEEDS)**.5)
        wins=sum(r["final"]>1.e-9 for r in matched)
        contrasts.append(dict(split=what,pair=pair,**mu,low=mu["final"]-width,high=mu["final"]+width,
                              wins=wins,signal=int(mu["final"]>1.e-9 and wins>=2)))
    for row in summary:
        print(what,row["arm"],*(round(row[c],4) for c in MEASURES[:5]))
    return dict(scores=all_rows,summary=summary,paired=paired,contrasts=contrasts)


def rank(data):
    order=sorted(range(len(data)),key=data.__getitem__)
    out=[0.]*len(data)
    i=0
    while i<len(data):
        j=i+1
        while j<len(data) and data[order[i]]==data[order[j]]:
            j+=1
        for k in order[i:j]:
            out[k]=(i+j-len(data))/2.
        i=j
    return out


def corr(x,y):
    u,v=rank(x),rank(y)
    total=(sum(i*i for i in u)*sum(j*j for j in v))**.5
    return sum(i*j for i,j in zip(u,v))/total if total else None


def audit_probes(groups):
    events={}
    for s,v,m in KEYS:
        rows=groups["probes"][s,v,m]
        assert len(rows)==(48 if m=="C" else 0)
        if not rows:
            continue
        real={(x["task"],x["epoch"]):x for x in groups["updates"][s,v,m]}
        for row in rows:
            t,e,code = row["task"],row["epoch"],row["variant"]
            assert t in range(3,11) and e in (1,10) and code in "DUP"
            assert abs(row["gap"]-row["gap_alt"]-row["response"])<1.e-10
            assert abs(row["full_at_alt"]-row["full_at_full"]-row["gap"])<1.e-10
            assert abs(row["alt_at_alt"]-row["alt_at_full"]-row["gap_alt"])<1.e-10
            assert abs(row["full_at_full"]-real[t,e]["q_final"])<1.e-10
            if code=="D":
                assert abs(row["relative_slope"]-1)<1.e-8
            events[s,v,t,e,code]=dict(row,old_delta=row["alt_old_ce"]-row["full_old_ce"],
                                       new_delta=row["alt_new_ce"]-row["full_new_ce"],
                                       old_pp=row["alt_old_pct"]-row["full_old_pct"],
                                       new_pp=row["alt_new_pct"]-row["full_new_pct"])
    assert len(events)==288
    forecasts,byseed,overall=[],[],[]
    for code in "DUP":
        rows=[r for r in events.values() if r["variant"]==code]
        averages={metric:mean(x[metric] for x in rows)
                  for metric in ("relative_slope","relative_step","gap","old_delta","new_delta","old_pp","new_pp")}
        overall.append(dict(variant=code,n=len(rows),**averages,
                       reversals=sum(r["reversed"] for r in rows),ties=sum(r["tied"] for r in rows),
                       positive_gap=sum(r["gap"]>1.e-12 for r in rows),
                       higher_old_ce=sum(r["old_delta"]>0 for r in rows),
                       max_error=max(r["residual"] for r in rows)))
        for s in SEEDS:
            paired=[]
            for v in (0,1):
                for t in range(3,11):
                    a,b=(events[s,v,t,e,code] for e in (1,10))
                    assert abs(a["relative_slope"]-b["relative_slope"])<1.e-8
                    paired.append(dict(seed=s,reverse=v,task=t,variant=code,
                                       response=abs(a["response"]),norm=a["relative_slope"],
                                       step=b["relative_step"],gap=b["gap"],old_ce=b["old_delta"]))
            forecasts.extend(paired)
            for endpoint in ("step","gap","old_ce"):
                y=[r[endpoint] for r in paired]
                first=corr([r["response"] for r in paired],y)
                other=corr([r["norm"] for r in paired],y)
                byseed.append(dict(seed=s,variant=code,target=endpoint,n=len(paired),
                                  rho_response=first,rho_norm=other,
                                  win=int(first is not None and other is not None and first>other)))
        steps=[r for r in byseed if r["variant"]==code and r["target"]=="step"]
        positive=all(r["rho_response"] is not None for r in steps) and mean(
            r["rho_response"] for r in steps)>0
        print(code,"direction signal",positive and sum(r["win"] for r in steps)>=2)
    return dict(diagnostic=overall,forecasts=forecasts,correlations=byseed)



def persistence_checks(probes,forecasts):
    # Exploratory only. Does the task number or repeating the previous
    # measurement explain the predictive correlations?
    first={(r["seed"],r["reverse"],r["task"]): r for r in probes
           if r["variant"]=="P" and r["epoch"]==1}
    out=[]
    for s in SEEDS:
        group=[r for r in forecasts if r["seed"]==s and r["variant"]=="P"]
        assert len(group)==16
        early=[first[s,r["reverse"],r["task"]] for r in group]
        for metric in ("step","gap","old_ce"):
            y=[r[metric] for r in group]
            out.append(dict(seed=s,target=metric,
                       rho_task=corr([r["task"] for r in group],y),
                       rho_prior_step=corr([r["relative_step"] for r in early],y),
                       rho_prior_gap=corr([r["gap"] for r in early],y)))
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="optional directory of 30 scalar JSON records")
    parser.add_argument("--out", type=Path, default=HERE)
    args=parser.parse_args()
    if args.source and any((args.out/(x+".csv")).exists() for x in RAW):
        raise FileExistsError("import into an empty folder")
    tables=unpack(args.source) if args.source else read(args.out)
    groups,info,orders,resources=check_training(tables)
    results=defaultdict(list)
    for split in ("checks","trajectory"):
        for name,records in analyze(groups,info,orders,split).items():
            results[name].extend(records)
    results.update(audit_probes(groups))
    results["posthoc"]=persistence_checks(tables["probes"],results["forecasts"])
    args.out.mkdir(exist_ok=True,parents=True)
    if args.source:
        for name in RAW:
            save(args.out,name,tables[name])
    save(args.out,"resources",resources)
    for name,records in results.items():
        save(args.out,name,records)


if __name__=="__main__":
    main()
