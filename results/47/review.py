"""Rebuild study 47 results using scalar records. No training data or GPU."""
import argparse
import csv
import json
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MODES = "CDPF"
SEEDS = (64, 65, 66)
RAW = ("seeds","stages","history","updates","trajectory","checks","orders")
KEYS = [(seed,rev,arm) for seed in SEEDS for rev in (0,1) for arm in MODES]
DIMS = (64,48,128,576,256,512,2048,1024,2048,2048)
PAIRS = ("CD","CF","DF","PC","PD","PF")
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
        return {k:(v if k in ("classes","arm","code") else float(v))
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
    for j,r in hist.items():
        raw = r["active_bytes"]
        extra = r["coefficient_bytes"]
        assert r["inverse_rms"]<=.01
        if mode=="F":
            assert raw==r["history_bytes"]==11_686_624 and extra==0
            continue
        ranks = [int(r[f"rank_{i}"]) for i in range(10)]
        assert raw==37_683_936+4*(10+sum(n*b for n,b in zip(DIMS,ranks)))
        assert raw<=42_029_128 and r["trace_error"]<=1.e-5
        assert r["history_bytes"]==raw-r["removed_bytes"]+extra
        assert r["removed_bytes"]==(0 if mode=="C" else 25_997_312)
        if mode=="P" and j>1:
            assert extra==4*sum(x*y for x,y in zip(ranks[::2],ranks[1::2]))
            energy=r["inherited_sq"]
            assert isclose(energy,r["inherited"]**2,rel_tol=2e-5,abs_tol=1e-15)
            assert abs(r["projected_sq"]+r["error_sq"]-energy)<=2e-5*energy+1e-15
            assert r["response_error"]<=1.e-10*energy+1.e-15
        else:
            assert extra==0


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
            assert st["corrections"]==(st["epochs"] if m!="F" and t>1 else 0)
        actions=groups["updates"][k]
        assert len(actions)==r["corrections"]==sum(u["corrections"] for u in stages0.values())
        assert r["accepted"]==sum(x["reference"] for x in actions)
        assert {(a["task"],a["epoch"]) for a in actions}=={
            (i,e) for i,x in stages0.items() for e in range(1,int(x["corrections"])+1)}
        for x in actions:
            assert not x["rotated"]
            if x["reference"]:
                assert x["q_final"]<0 and max(abs(x["first"]),x["second"])<=1e-6
        assert r["history_bytes"]==max(t["history_bytes"] for t in h.values())
        assert r["active_bytes"]==max(t["active_bytes"] for t in h.values())
        fraction=[t["projected_sq"]/t["inherited_sq"] for t in h.values()
                  if t.get("inherited_sq",0)>0]
        resources.append(dict(seed=s,reverse=v,arm=m,history_mib=r["history_bytes"]/2**20,
                              active_mib=r["active_bytes"]/2**20,peak_mib=r["peak_bytes"]/2**20,
                              fit_write_s=r["seconds"],wall_s=r["wall_seconds"],
                              max_coeff_mib=max(t["coefficient_bytes"] for t in h.values())/2**20,
                              captured=mean(fraction) if fraction else ""))
    for s,v,m in KEYS:
        for t in range(1,11):
            assert orders[s,v,m][t]["classes"]==orders[s,1-v,"C"][11-t]["classes"]
        for j in range(1,2 if m=="F" else 3):
            for metric in ("epochs","selection","validation_loss","validation_pct"):
                assert stages[s,v,m][j][metric]==stages[s,v,"C"][j][metric]
        if m!="F":
            for j in (1,2):
                for c in ("inherited","scale",*(f"rank_{i}" for i in range(10))):
                    assert hist[s,v,m][j][c]==hist[s,v,"C"][j][c]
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
            if j<=(1 if m=="F" else 2):
                other=points[s,v,"C"][j,t]
                assert row["accuracy_pct"]==other["accuracy_pct"] and abs(row["loss"]-other["loss"])<1e-7
    all_rows=[dict(split=what,seed=s,reverse=v,arm=m,**scores[s,v,m]) for s,v,m in KEYS]
    summary=[dict(split=what,arm=m,**{col:mean(scores[s,v,m][col] for s in SEEDS for v in (0,1))
             for col in MEASURES}) for m in MODES]
    paired, contrasts, blocks = [],[],[]
    for pair in PAIRS:
        x,y=pair
        for s in SEEDS:
            byblock=defaultdict(dict)
            for v in (0,1):
                for t in range(1,11):
                    block=orders[s,v,x][t]["block"]
                    byblock[block][t]=(points[s,v,x][10,t]["accuracy_pct"]-
                                       points[s,v,y][10,t]["accuracy_pct"])
            deltas=[]
            for block in sorted(byblock):
                early,late=sorted(byblock[block])
                assert early+late==11
                d1,d2=byblock[block][early],byblock[block][late]
                blocks.append(dict(split=what,pair=pair,seed=s,block=block,early_position=early,
                                   late_position=late,early_delta=d1,late_delta=d2,contrast=d1-d2))
                if early<=2:
                    deltas.append(d1-d2)
            assert len(deltas)==4
            diffs={c:mean(scores[s,v,x][c]-scores[s,v,y][c] for v in (0,1)) for c in MEASURES}
            assert abs(mean(deltas)-diffs["early"]+diffs["late_two"])<1.e-7
            paired.append(dict(split=what,pair=pair,seed=s,**diffs,interaction=mean(deltas)))
        group=[z for z in paired if z["pair"]==pair]
        contrasts.append(dict(split=what,pair=pair,
                         **{col:mean(z[col] for z in group) for col in (*MEASURES,"interaction")},
                         position_wins=sum(z["interaction"]>1.e-9 for z in group),
                         final_wins=sum(z["final"]>1.e-9 for z in group)))
    if what=="check":
        by={z["pair"]:z for z in contrasts}
        cd,pc,pd=by["CD"],by["PC"],by["PD"]
        pos=cd["position_wins"]==3 and cd["early"]>1.e-9
        candidate=(pc["final"]>=-.30-1.e-9 and cd["early"]>1.e-9 and
                   pd["early"]>=.5*cd["early"]-1.e-9 and pc["late_acquired"]>1.e-9)
        print("position",pos,"late cost",cd["late_five"]<-1.e-9,"candidate",candidate)
    for row in summary:
        print(what,row["arm"],*(round(row[c],4) for c in MEASURES[:5]))
    return dict(scores=all_rows,summary=summary,paired=paired,contrasts=contrasts,blocks=blocks)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="optional directory of 24 scalar JSON records")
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
    args.out.mkdir(exist_ok=True,parents=True)
    if args.source:
        for name in RAW:
            save(args.out,name,tables[name])
    save(args.out,"resources",resources)
    for name,records in results.items():
        save(args.out,name,records)


if __name__=="__main__":
    main()
