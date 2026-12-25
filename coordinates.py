"""Constrained choice of a shared update with the new head held fixed."""
from itertools import product
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter
import torch

from cycles import BASE,history_bytes
from run import write_csv
from sections import split_data, predictions, past
from sets import (History,Network,batches,configure,cpu_copy,guard,score,train_arm,train_task)
from theo_cl.budget import Budget,CAP

OUT = Path("outputs/41")
SEEDS = (38,39,40,41,42)
MODES = ("P","W","C","S","G")
GRID = tuple(i/8 for i in range(9))
TABLES = ("seeds","stages","trajectory","updates","history","grid")


def choices(rows):
    reference = rows[-1]
    assert reference["a"]==reference["b"]==1.
    for r in rows:
        r["feasible"] = int(r["valid_ce"]<=reference["valid_ce"]+1.e-10 and
                            r["valid_pct"]>=reference["valid_pct"])
    feasible = [r for r in rows if r["feasible"]]
    def select(key):
        return min(feasible,key=lambda r:(r[key],r["valid_ce"],-r["valid_pct"],-r["a"],-r["b"]))
    return select("q"),select("distance")


def positions(net,t,start,full):
    keys = [f"body.{i}.weight" for i in range(5)]
    assert all(torch.equal(x,full[k]) for k,x in start.items()
               if k not in keys and k!=f"head.{t}.weight")
    net.load_state_dict(full)
    parts = [(start[k].cuda(),full[k].cuda(),w) for k,w in zip(keys,net.weights(),strict=True)]
    @torch.no_grad()
    def place(a,b):
        for i,(x,y,w) in enumerate(parts):
            torch.lerp(x,y,a if i<3 else b,out=w)
    return place


@torch.no_grad()
def coefficients(net,h,start,full):
    net.load_state_dict(start)
    base = net.flat().double()
    grad = h.gradient(net,base,True)
    net.load_state_dict(full)
    d = net.flat().double()-base
    hd = h.gradient(net,d,False)
    split = sum(w.numel() for w in net.weights()[:3])
    result = []
    for sl in (slice(None,split),slice(split,None)):
        v = d[sl]
        result.extend((float(grad[sl]@v),.5*float(hd[sl]@v),float(v@v)))
    assert all(isfinite(x) for x in result) and min(result[1],result[4])>=-1.e-7
    return result


class Choice:
    def __init__(self,mode):
        self.mode = mode
        self.entries = []
        self.times = {}

    @torch.no_grad()
    def record(self,net,history,seed,task,split,start,end):
        # train_arm appends this same end dictionary to snapshots after this callback.
        torch.cuda.synchronize()
        stamp = perf_counter()
        full = dict(end)
        l1,h1,n1,l2,h2,n2 = coefficients(net,history,start,full)
        place = positions(net,task,start,full)
        rows = []
        for a,b in product(GRID,repeat=2):
            place(a,b)
            ce,acc = score(net,task,split[1])
            rows.append(dict(seed=seed,arm=self.mode,task=task+1,a=a,b=b,
                             l1=l1,h1=h1,n1=n1,l2=l2,h2=h2,n2=n2,
                             q=a*l1+b*l2+a*a*h1+b*b*h2,distance=a*a*n1+b*b*n2,
                             valid_ce=ce,valid_pct=acc))
        assert all(torch.equal(x.cpu(),full[k]) for k,x in net.state_dict().items())
        p,w = choices(rows)
        selected = p if self.mode=="P" else w
        for r in rows:
            r.update(q_choice=int(r is p),w_choice=int(r is w),selected=int(r is selected))
        place(selected["a"],selected["b"])
        end.update(cpu_copy(net))
        assert torch.equal(end[f"head.{task}.weight"],full[f"head.{task}.weight"])
        self.entries.append((task,start,full,end,rows))
        torch.cuda.synchronize()
        self.times[task+1] = perf_counter()-stamp
        print("point",seed,task+1,sum(r["feasible"] for r in rows),selected["a"],selected["b"],flush=True)

    @torch.no_grad()
    def inspect(self,check):
        # No audit inputs are supplied to record() or the history.
        net = Network().cuda().eval()
        teachers,grid = [],[]
        for t,start,full,chosen,rows in self.entries:
            assert t==len(teachers)+1
            net.load_state_dict(start)
            teachers.append(predictions(net,t-1,check)[0])
            initial = past(net,t,check,teachers)
            base,pre = score(net,t,check[t])
            place = positions(net,t,start,full)
            for r in rows:
                place(r["a"],r["b"])
                if r["selected"]:
                    assert all(torch.equal(x.cpu(),chosen[k]) for k,x in net.state_dict().items())
                loss,acc = score(net,t,check[t])
                delta = past(net,t,check,teachers)-initial
                ce,kl,pp = delta.mean(0).tolist()
                r.update(check_base=base,check_before=pre,check_ce=loss,check_pct=acc,
                         old_ce=ce,old_kl=kl,old_pp=pp,worst=float(delta[:,0].max()))
                if r["a"]==r["b"]==0:
                    assert max(abs(ce),abs(kl),abs(pp))<1.e-8
            grid.extend(rows)
            print("probe",rows[0]["seed"],t+1,len(grid),flush=True)
        self.entries.clear()
        return grid


def validate():
    torch.manual_seed(742)
    net = Network().cuda()
    x = torch.randn(384,3,32,32,device="cuda")
    y = torch.randint(10,(384,),device="cuda")
    data = ((x[:256],y[:256]),(x[256:],y[256:]))
    h = Budget("C",lambda r:None)
    h.update(net,x[:125],0)
    start = cpu_copy(net)
    full,stage,records = train_task(net,h,data,0,h.arm,1,trial=True,pairwise=True,initial_lr=.05)
    assert len(records)==2 and h.size()<=CAP
    panel = Choice("P")
    panel.record(net,h,0,1,data,start,full)
    net.load_state_dict(start)
    base = net.flat().double()
    entries = panel.entries[0]
    place = positions(net,1,start,entries[2])
    for row in entries[-1][::21]:
        place(row["a"],row["b"])
        d = net.flat().double()-base
        a = float((h.gradient(net,base,True)+.5*h.gradient(net,d,False))@d)
        assert abs(a-row["q"])<1.e-6*(1.+abs(a))
    grid = panel.inspect([data[1],data[1]])
    assert len(grid)==81 and abs(grid[-1]["valid_ce"]-stage["validation_loss"])<1.e-8
    net.load_state_dict(full)
    h.update(net,x[125:250],1)
    print("checked",h.size(),len(grid),flush=True)


def run(seed,mode,data,check,root):
    torch.cuda.reset_peak_memory_stats()
    rows = []
    h = History(BASE[mode]) if mode in ("S","G") else Budget(
        "C",lambda r:rows.append(dict(seed=seed,arm=mode,**r)))
    panel = Choice(mode) if mode in ("P","W") else None
    raw = train_arm(seed,h.arm,data,root,folder=OUT,pairwise=True,
                    initial_lr=.01 if mode=="G" else .05,history=h,path_recorder=panel)
    peak = torch.cuda.max_memory_allocated()
    for group in raw.values():
        for row in group:
            row["arm"] = mode
    for row in raw["stages"]:
        dt = panel.times.get(row["after"],0.) if panel else 0.
        row["choice_seconds"] = dt
        row["fit_seconds"] += dt
    info = raw["seeds"][0]
    info["choice_seconds"] = sum(r["choice_seconds"] for r in raw["stages"])
    info["seconds"] = sum(r["fit_seconds"]+r["memory_seconds"] for r in raw["stages"])
    info.update(history_bytes=history_bytes(h) if mode in ("S","G") else h.size(),peak_bytes=peak)
    raw["history"] = rows
    raw["grid"] = []
    elapsed = extra_peak = 0
    if panel:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stamp = perf_counter()
        raw["grid"] = panel.inspect(check)
        torch.cuda.synchronize()
        elapsed = perf_counter()-stamp
        extra_peak = torch.cuda.max_memory_allocated()
    info.update(probe_seconds=elapsed,probe_peak_bytes=extra_peak)
    return raw


def verify(seed,mode,raw):
    assert [len(raw[k]) for k in TABLES if k!="updates"]==[
        1,10,65,0 if mode in ("S","G") else 9,729 if mode in ("P","W") else 0]
    assert all((r["seed"],r["arm"])==(seed,mode) for group in raw.values() for r in group)
    assert all(isfinite(v) for rows in raw.values() for r in rows for v in r.values()
               if isinstance(v,(int,float)))
    assert all(r["history_bytes"]<=CAP for r in raw["history"])
    assert bool(raw["updates"])==(mode in ("C","P","W"))
    for j in range(2,11):
        if mode in ("P","W"):
            grid = [r for r in raw["grid"] if r["task"]==j]
            assert len(grid)==81 and sum(r["selected"] for r in grid)==1
            assert abs(raw["stages"][j-1]["validation_loss"]-grid[-1]["valid_ce"])<1.e-8


def main():
    configure()
    OUT.mkdir(exist_ok=True,parents=True)
    print("start",guard(OUT),flush=True)
    validate()
    root = os.environ["IMAGE_ROOT"]
    tables = {k:[] for k in TABLES}
    for i,seed in enumerate(SEEDS):
        data,check = split_data(batches(root,seed))
        for mode in MODES[i:]+MODES[:i]:
            idx = MODES.index(mode)
            path = OUT/f"{seed}-{idx}.json"
            if path.exists():
                raw = json.loads(path.read_text())
            else:
                print("begin",seed,idx,flush=True)
                raw = run(seed,mode,data,check,root)
            verify(seed,mode,raw)
            if not path.exists():
                tmp = path.with_suffix(".part")
                tmp.write_text(json.dumps(raw,allow_nan=False))
                tmp.replace(path)
                print("saved",seed,idx,guard(OUT),flush=True)
            for k in TABLES:
                tables[k].extend(raw[k])
        del data,check
    assert [len(tables[k]) for k in TABLES if k!="updates"]==[25,250,1625,135,7290]
    for name,rows in tables.items():
        tmp = OUT/(name+".tmp")
        write_csv(tmp,rows)
        tmp.replace(OUT/(name+".csv"))
    print("done",guard(OUT),flush=True)


if __name__=="__main__":
    main()
