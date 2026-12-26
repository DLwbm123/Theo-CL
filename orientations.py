"""Controlled orientation intervention during the actual training trajectory."""
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter
import torch

from cycles import BASE,history_bytes
from sections import split_data
from sets import History,Network,batches,configure,cpu_copy,guard,score,train_arm,train_task
from run import write_csv
from theo_cl.budget import Budget,CAP,materialize
from theo_cl.shared import Shared

OUT = Path("outputs/42")
SEEDS = (43,44,45,46,47)
MODES = ("C","R","F","S")
TABLES = ("seeds","stages","trajectory","updates","history","checks")


def reflect(a):
    # The input is a fresh increment, never a retained tensor.
    a[1::2].neg_()
    a[:,1::2].neg_()
    return a


class Reflected(Budget):
    def increments(self,R,S):
        left,right = super().increments(R,S)
        return reflect(left),reflect(right)


class Snapshots:
    def __init__(self):
        self.states = []

    def record(self,net,history,seed,task,split,start,end):
        assert task==len(self.states)+1
        self.states.append(start)
        self.last = end

    @torch.no_grad()
    def measure(self,seed,mode,check):
        net = Network().cuda()
        rows = []
        for t,state in enumerate(self.states+[self.last]):
            net.load_state_dict(state)
            ce,acc = score(net,t,check[t])
            net.load_state_dict(self.last)
            loss,final = score(net,t,check[t])
            rows.append(dict(seed=seed,arm=mode,task=t+1,learned_ce=ce,learned_pct=acc,
                             final_ce=loss,final_pct=final))
        return rows


def validate():
    torch.manual_seed(816)
    x = torch.randn(384,3,32,32,device="cuda")
    y = torch.randint(10,(384,),device="cuda")
    net = Network().cuda()
    c,r = (cls("C",lambda row:None) for cls in (Budget,Reflected))
    gap = 0.
    for t in range(2):
        sample = x[t*125:t*125+125]
        for h in (c,r):
            h.update(net,sample,t)
            assert h.size()<=CAP
        for j,(left,right) in enumerate(zip(c.blocks,r.blocks,strict=True)):
            assert torch.equal(c.maps[j],r.maps[j])
            for a,b in zip(left[:2],right[:2],strict=True):
                u,v = materialize(a),materialize(b)
                assert torch.allclose(u.diag(),v.diag(),rtol=2.e-4,atol=1.e-9)
                gap = max(gap,float((reflect(u)-v).norm()/v.norm()))
    assert gap<1.e-4
    start = cpu_copy(net)
    for h in (c,r):
        net.load_state_dict(start)
        _,_,events = train_task(net,h,((x[:256],y[:256]),(x[256:],y[256:])),
                                0,h.arm,2,trial=True,pairwise=True,initial_lr=.05)
        assert len(events)==2 and any(row["reference"] for row in events)
    print("checked",c.size(),r.size(),gap,flush=True)


def run(seed,mode,data,check,root):
    torch.cuda.reset_peak_memory_stats()
    rows = []
    def record(row):
        rows.append(dict(seed=seed,arm=mode,**row))
    if mode=="S":
        hist = History(BASE[mode])
    elif mode=="F":
        hist = Shared(False,record)
    else:
        hist = (Budget if mode=="C" else Reflected)("C",record)
    tracker = Snapshots()
    raw = train_arm(seed,hist.arm,data,root,folder=OUT,pairwise=True,initial_lr=.05,
                    history=hist,path_recorder=tracker)
    for group in raw.values():
        for row in group:
            row["arm"] = mode
    info = raw["seeds"][0]
    info.update(history_bytes=history_bytes(hist) if mode=="S" else hist.size(),
                peak_bytes=torch.cuda.max_memory_allocated())
    raw["history"] = rows
    torch.cuda.synchronize()
    begin = perf_counter()
    raw["checks"] = tracker.measure(seed,mode,check)
    torch.cuda.synchronize()
    info.update(check_seconds=perf_counter()-begin)
    return raw


def verify(seed,mode,raw):
    assert [len(raw[k]) for k in TABLES if k!="updates"]==[1,10,65,0 if mode=="S" else 9,10]
    assert all((r["seed"],r["arm"])==(seed,mode) for rows in raw.values() for r in rows)
    assert all(isfinite(v) for rows in raw.values() for r in rows for v in r.values()
               if isinstance(v,(int,float)))
    assert all(r["history_bytes"]<=CAP for r in raw["history"])
    assert bool(raw["updates"])==(mode in ("C","R"))
    assert not any(r["rotated"] for r in raw["updates"])


def main():
    configure()
    OUT.mkdir(exist_ok=True,parents=True)
    print("start",guard(OUT),flush=True)
    validate()
    root = os.environ["IMAGE_ROOT"]
    tables = {k:[] for k in TABLES}
    for i,seed in enumerate(SEEDS):
        data,check = split_data(batches(root,seed))
        j = i%len(MODES)
        for mode in MODES[j:]+MODES[:j]:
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
    assert [len(tables[k]) for k in TABLES if k!="updates"]==[20,200,1300,135,200]
    for name,rows in tables.items():
        tmp = OUT/(name+".tmp")
        write_csv(tmp,rows)
        tmp.replace(OUT/(name+".csv"))
    print("done",guard(OUT),flush=True)


if __name__=="__main__":
    main()
