"""Label residual and late progress probes on a locked shared-start experiment."""
import json
from math import isfinite, log
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from run import write_csv
from sets import (batches, configure, cpu_copy, guard, Network, score,
                  train_arm, train_task)
from theo_cl.budget import CAP
from theo_cl.segments import TOL
from sections import (Panel, TABLES as ORIGINAL, MODES, split_data, segment, predictions,
                      past, differences, measure as fixed_measure, byte_total)

OUT = Path("outputs/40")
SEEDS = (33,34,35,36,37)
TABLES = ORIGINAL+("late",)


@torch.enable_grad()
def residual(net,t,samples):
    """Gradient of original labelled CE, including the actual BN Jacobian."""
    x,y = samples
    net.eval()
    acc = torch.zeros_like(net.flat(),dtype=torch.double)
    for a,b in zip(x.split(64),y.split(64),strict=True):
        loss = F.cross_entropy(net(a,t).double(),b,reduction="sum")
        parts = torch.autograd.grad(loss,net.weights())
        acc.add_(torch.cat([p.flatten() for p in parts]))
    assert torch.isfinite(acc).all()
    return acc.div_(len(y))


def difference(start,state):
    return torch.cat([(state[k].double()-start[k].double()).flatten()
                      for k in (f"body.{j}.weight" for j in range(5))]).cuda()


class Readout(Panel):
    """Only this sidecar sees labels at write time. No change to training."""
    def __init__(self,seed):
        super().__init__(seed)
        self.totals = None
        self.current = None
        self.late = []
        self.project_seconds = 0.

    def stream(self,data):
        for train,valid in data:
            self.current = train
            yield train,valid
            self.current = None

    def indices(self,t):
        idx = np.random.default_rng([self.seed,t,300]).choice(len(self.current[0]),125,replace=False)
        return torch.as_tensor(idx,device="cuda")

    @torch.no_grad()
    def update(self,model,x,t):
        ranks = super().update(model,x,t)
        beg = perf_counter()
        ids = self.indices(t)
        assert torch.equal(x,self.current[0][ids])
        part = residual(model,t,(x,self.current[1][ids]))
        all_rows = residual(model,t,self.current)
        if self.totals is None:
            self.totals = [part,all_rows]
        else:
            self.totals[0].add_(part)
            self.totals[1].add_(all_rows)
        torch.cuda.synchronize()
        self.extra[-1].update(gradient_bytes=byte_total(self.totals),
                              gradient_seconds=perf_counter()-beg)
        return ranks

    def record(self,net,history,seed,task,split,start,end,trial=False):
        super().record(net,history,seed,task,split,start,end,trial)
        stamp = perf_counter()
        for t,origin,state,e,_ in self.entries[-len(MODES):]:
            assert t==task and origin is start
            d = difference(origin,state)
            e.update(small=float(self.totals[0]@d)/t,large=float(self.totals[1]@d)/t)
        self.project_seconds += perf_counter()-stamp


def bracket(fun,target):
    """Nearest endpoint crossing visible on a 32-interval grid, not a global root claim."""
    grid = [fun(k/32.) for k in range(32,-1,-1)]
    assert grid[0]<=target+1.e-8 and grid[-1]>target
    # Moving backwards from the endpoint, CE normally increases.
    reversals = sum(y<x-1.e-6 for x,y in zip(grid,grid[1:]))
    count = sum((x<=target)!=(y<=target) for x,y in zip(grid,grid[1:]))
    if abs(grid[0]-target)<=1.e-10:
        return 1.,reversals,count
    n = next(i for i,x in enumerate(grid) if x>target)
    lo,hi = 1.-n/32.,1.-(n-1)/32.
    for _ in range(23):
        mid = (lo+hi)*.5
        if fun(mid)<=target:
            hi = mid
        else:
            lo = mid
    return hi,reversals,count


def temperature(log_probs,y,target):
    # Scaling log probabilities is equivalent to scaling logits up to row offsets.
    def loss(a):
        return float(F.cross_entropy(a*log_probs,y))
    if abs(loss(1.)-target)<=1.e-10:
        return 1.,loss(1.)
    if target>=log(log_probs.shape[1]):
        return None,None
    assert loss(1.)<target
    lo,hi = 0.,1.
    for _ in range(34):
        x = (lo+hi)*.5
        if loss(x)<=target:
            hi = x
        else:
            lo = x
    assert abs(loss(hi)-target)<=TOL
    assert torch.equal((hi*log_probs).argmax(1),log_probs.argmax(1))
    return hi,loss(hi)


@torch.no_grad()
def inspect(panel,entries,check):
    """Runs after every trajectory and every training forecast has been locked."""
    net = Network().cuda().eval()
    teachers = []
    oracle = torch.zeros_like(net.flat(),dtype=torch.double)
    by = {(r["task"],r["rule"],r["level"]):r for r in panel.paths}
    for i,(t,start,end,info,estimates) in enumerate(entries):
        rule = info["rule"]
        position = segment(net,t,start,end)
        if rule=="C":
            assert len(teachers)==t-1 and entries[i+1][3]["rule"]=="F"
            teachers.append(predictions(net,t-1,check)[0])
            oracle.add_(residual(net,t-1,check[t-1]))
            initial = past(net,t,check,teachers)
            p0 = [predictions(net,j,check)[0] for j in range(t)]
            errors = [p.exp()-F.one_hot(check[j][1],p.shape[1]) for j,p in enumerate(teachers)]
            base,pre = score(net,t,check[t])
            target = max(info["check_end"],entries[i+1][3]["check_end"])
        info["oracle"] = float(oracle@difference(start,end))/t
        def label_term():
            vals = [(errors[j]*(predictions(net,j,check)[0]-p0[j])).sum(1).mean()
                    for j in range(t)]
            return float(torch.stack(vals).mean())
        def identify(row,prefix):
            err = label_term()
            row[prefix+"_residual"] = err
            assert abs(row[prefix+"_old_ce"]-row[prefix+"_old_kl"]-err)<1.e-8
        def loss(x):
            position(x)
            return score(net,t,check[t])[0]
        for level,_,_ in estimates:
            row = by[t+1,rule,level]
            if row["check_r"] is None:
                row["matched_residual"] = None
            else:
                position(row["check_r"])
                identify(row,"matched")
        position(1.)
        ce,acc = score(net,t,check[t])
        assert abs(ce-info["check_end"])<1.e-8
        differences(info,"end",initial,past(net,t,check,teachers),ce,acc,base,pre)
        identify(info,"end")
        if rule not in ("C","F"):
            continue
        row = dict(seed=panel.seed,task=t+1,rule=rule,target_ce=target,common=base-target)
        if base<=target:
            row.update(tau=None,head_ce=None,r=None,reversals=None,crossings=None)
            differences(row,"late",initial,None,None,None,base,pre)
            row["late_residual"] = None
        else:
            tau,adjusted = temperature(*predictions(net,t,check),target)
            r,rev,cross = bracket(loss,target)
            row.update(tau=tau,head_ce=adjusted,r=r,reversals=rev,crossings=cross)
            position(r)
            ce,acc = score(net,t,check[t])
            assert abs(ce-target)<=TOL
            differences(row,"late",initial,past(net,t,check,teachers),ce,acc,base,pre)
            identify(row,"late")
        panel.late.append(row)


def measure(panel,check,stages):
    entries = list(panel.entries)
    stamp = perf_counter()
    fixed_measure(panel,check,stages)
    inspect(panel,entries,check)
    torch.cuda.synchronize()
    return perf_counter()-stamp


def validate():
    torch.manual_seed(913)
    net = Network().cuda()
    panel = Readout(0)
    data = torch.randn(384,3,32,32,device="cuda")
    labels = torch.randint(10,(384,),device="cuda")
    split = ((data[:256],labels[:256]),(data[256:],labels[256:]))
    panel.current = split[0]
    panel.update(net,data[panel.indices(0)],0)
    start = cpu_copy(net)
    state,stage,actions = train_task(net,panel,split,0,"joint2",1,trial=True,initial_lr=.05,
                                   pairwise=True)
    assert len(actions)==2 and panel.size()<=CAP
    panel.record(net,panel,0,1,split,start,state,trial=True)
    # Use the synthetic training labels as probes here to exercise the late path.
    measure(panel,[split[1],split[0]],[None,stage])
    assert len(panel.ends)==6 and len(panel.paths)==18 and len(panel.late)==2
    r,_,count = bracket(lambda u:1.-(u-.2)*(u-.5)*(u-.8),1.)
    assert abs(r-.8)<1.e-7 and count==3
    tau,ce = temperature(torch.tensor([[1.,-1.]],device="cuda",dtype=torch.double),
                         torch.zeros(1,device="cuda",dtype=torch.long),.4)
    assert 0<tau<1 and abs(ce-.4)<TOL
    print("checked",panel.size(),panel.extra[0]["gradient_bytes"],flush=True)


def run(seed):
    torch.cuda.reset_peak_memory_stats()
    data,check = split_data(batches(os.environ["IMAGE_ROOT"],seed))
    panel = Readout(seed)
    t0 = perf_counter()
    raw = train_arm(seed,panel.arm,panel.stream(data),os.environ["IMAGE_ROOT"],folder=OUT,
                    pairwise=True,initial_lr=.05,history=panel,path_recorder=panel)
    for rows in raw.values():
        for row in rows:
            row["arm"] = "C"
    measure_seconds = measure(panel,check,raw["stages"])
    raw["seeds"][0].update(history_bytes=panel.size(),peak_bytes=torch.cuda.max_memory_allocated(),
                           shadow_seconds=panel.shadow_seconds,forecast_seconds=panel.forecast_seconds,
                           project_seconds=panel.project_seconds,measure_seconds=measure_seconds,
                           total_seconds=perf_counter()-t0)
    raw.update(ends=panel.ends,paths=panel.paths,history=panel.rows,extra=panel.extra,late=panel.late)
    return raw


def verify(seed,raw):
    assert [len(raw[k]) for k in TABLES if k!="updates"]==[1,10,65,9,54,162,9,18]
    assert all(x["seed"]==seed for rows in raw.values() for x in rows)
    assert all(x["history_bytes"]<=CAP for x in raw["history"])
    assert all(isfinite(v) for rows in raw.values() for x in rows for v in x.values()
               if isinstance(v,(int,float)))
    for r in raw["paths"]:
        if r["check_r"] is not None:
            assert 0<r["check_r"]<=1 and abs(r["matched_gain"]-r["level"])<=TOL


def main():
    configure()
    OUT.mkdir(exist_ok=True,parents=True)
    print("start",guard(OUT),flush=True)
    validate()
    tables = {k:[] for k in TABLES}
    for s in SEEDS:
        path = OUT/f"{s}.json"
        if path.exists():
            raw = json.loads(path.read_text())
        else:
            print("begin",s,flush=True)
            raw = run(s)
        verify(s,raw)
        if not path.exists():
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(raw,allow_nan=False))
            tmp.replace(path)
            print("saved",s,guard(OUT),flush=True)
        for k in TABLES:
            tables[k].extend(raw[k])
    for k,rows in tables.items():
        path = OUT/(k+".tmp")
        write_csv(path,rows)
        path.replace(OUT/(k+".csv"))
    print("done",guard(OUT),flush=True)


if __name__=="__main__":
    main()
