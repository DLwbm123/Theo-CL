"""Common-anchor CIFAR experiment. Only C's locked training path is propagated."""
import json
from math import isfinite
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from run import write_csv
from sets import (batches, configure, cpu_copy, guard, Network, score,
                  train_arm, train_task)
from theo_cl.budget import Budget, CAP
from theo_cl.vision import patch_rows, subspace
from theo_cl.segments import LEVELS, TOL, crossing

OUT = Path("outputs/39")
SEEDS = (28,29,30,31,32)
MODES = ("C","F","G","S","O","K")
TABLES = ("seeds","stages","trajectory","updates","history","ends","paths","extra")


def split_data(data):
    # 'check' never enters training, early stopping, or step prediction.
    train,check = [],[]
    for (x,y),valid in data:
        assert len(x)==len(y)==4750 and len(valid[0])==250
        check.append((x[:250].clone(),y[:250].clone()))
        train.append(((x[250:].clone(),y[250:].clone()),valid))
    return train,check


def allocate(gram, previous):
    """SC-GPM equations 3-5, image stream setting, one unit reserved."""
    vals,vec = torch.linalg.eigh(gram)
    vals = vals.clamp_min(0.).flip(0)
    assert vals[0]>0
    count = int(torch.searchsorted(vals.cumsum(0), .985*vals.sum()))+1
    x = vals[:count]/vals[0]
    axes = vec.flip(1)[:,:count]
    omega = (axes*(11*x/(1+10*x)))@axes.T
    if previous is not None:
        omega.add_(previous.to(gram.device))
    lam,v = torch.linalg.eigh(omega)
    def passing(c):
        return (1+c-lam).clamp(0,1)
    hi = 0.
    if float(passing(0.).sum())<1.:
        lo,hi = 0.,float(lam.max())+1.
        for _ in range(48):
            mid = (lo+hi)/2
            if float(passing(mid).sum())>=1.:
                hi = mid
            else:
                lo = mid
    q = passing(hi)
    assert float(q.sum())>=1.-1.e-8
    return omega.cpu(), (v*q)@v.T


def byte_total(a):
    if a is None:
        return 0
    if isinstance(a,np.ndarray):
        return a.nbytes
    if isinstance(a,torch.Tensor):
        return a.untyped_storage().nbytes()
    if isinstance(a,dict):
        a = a.values()
    return sum(byte_total(x) for x in a)


class Panel(Budget):
    """Keep every diagnostic state separate from Budget's operator and solver."""
    def __init__(self,seed):
        self.seed = seed
        self.rows,self.extra,self.entries,self.ends,self.paths = [],[],[],[],[]
        super().__init__("C",lambda r:self.rows.append(dict(seed=seed,arm="C",**r)))
        self.spaces = [(None,None)]*5
        self.sums = [None]*5
        self.usage = [None]*5
        self.other = {}
        self.shadow_seconds = 0.
        self.forecast_seconds = 0.

    @torch.no_grad()
    def update(self,net,x,t):
        ranks = super().update(net,x,t)
        torch.cuda.synchronize()
        clock = perf_counter()
        taps = []
        net.eval()
        net(x,t,capture=taps)
        self.other = {k:[] for k in MODES[2:]}
        for j,(feature,_) in enumerate(taps):
            a = patch_rows(feature,j).double()
            self.spaces[j],soft = subspace(a.cpu().numpy(),self.spaces[j],.97+.003*t,True)
            q = self.spaces[j][0]
            hard = np.eye(len(q))-q@q.T
            gram = a.T@a
            total = gram if self.sums[j] is None else gram+self.sums[j].to(a.device)
            self.sums[j] = total.cpu()
            owm = torch.cholesky_inverse(torch.linalg.cholesky(
                total+torch.eye(len(gram),device=a.device,dtype=a.dtype)))
            self.usage[j],consolidated = allocate(gram/len(a),self.usage[j])
            values = (torch.from_numpy(hard),torch.from_numpy(soft),owm,consolidated)
            for k,m in zip(MODES[2:],values,strict=True):
                buf = m.float().cpu().contiguous()
                assert torch.isfinite(buf).all()
                self.other[k].append(buf)
        torch.cuda.synchronize()
        self.extra.append(dict(seed=self.seed,after=t+1,write_seconds=perf_counter()-clock,
                               bytes=byte_total([self.spaces,self.sums,self.usage,self.other])))
        return ranks

    def record(self,net,history,seed,task,split,start,end,trial=False):
        assert history is self and seed==self.seed and task==self.count
        with torch.random.fork_rng(devices=[0]):
            shadow = Network().cuda()
            outcomes = [("C",end,None)]
            for j,k in enumerate(MODES[1:],1):
                shadow.load_state_dict(start)
                h = self if k=="F" else SimpleNamespace(maps=[m.cuda() for m in self.other[k]])
                lr = .01 if k=="G" else .05
                print("part",seed,task+1,j,flush=True)
                state,stage,actions = train_task(shadow,h,split,seed,"ridge",task,trial=trial,
                                                initial_lr=lr,pairwise=True)
                assert not actions
                self.shadow_seconds += stage["fit_seconds"]
                outcomes.append((k,state,stage))
                del h
            torch.cuda.synchronize()
            stamp = perf_counter()
            shadow.load_state_dict(start)
            anchor = shadow.flat().double()
            gradient = self.gradient(shadow,anchor,True)
            sample = tuple(x[:512] for x in split[0])
            base = score(shadow,task,sample)[0]
            for k,state,stage in outcomes:
                shadow.load_state_dict(state)
                d = shadow.flat().double()-anchor
                lin = float(gradient@d)
                half = .5*float(d@self.gradient(shadow,d,False))
                assert isfinite(lin) and isfinite(half) and half>=-1.e-7
                desc = dict(seed=seed,task=task+1,rule=k)
                row = dict(**desc,train_base=base,linear=lin,half_quad=half,norm2=float(d@d))
                if stage is not None:
                    row.update({name:stage[name] for name in BRANCH})
                self.ends.append(row)
                position = segment(shadow,task,start,state)
                def loss(r):
                    position(r)
                    return score(shadow,task,sample)[0]
                last = loss(1.)
                row["train_end"] = last
                estimates = []
                for level in LEVELS:
                    r = crossing(loss,base,last,level)
                    if r is not None:
                        assert abs(base-loss(r)-level)<=TOL
                    estimates.append((level,r,loss(r) if r is not None else None))
                self.entries.append((task,start,state,row,estimates))
            torch.cuda.synchronize()
            self.forecast_seconds += perf_counter()-stamp
        assert all(torch.equal(v.cpu(),end[key]) for key,v in net.state_dict().items())


BRANCH = ("epochs","selection","validation_loss","validation_pct","fit_seconds","initial_lr")


def segment(net,t,start,end):
    net.load_state_dict(start)
    fitted = net.weights()+[net.head[t].weight]
    keys = [f"body.{i}.weight" for i in range(5)]+[f"head.{t}.weight"]
    assert all(torch.equal(x,end[k]) for k,x in start.items() if k not in keys)
    values = [(start[k].to(w.device),end[k].to(w.device),w) for k,w in zip(keys,fitted,strict=True)]
    @torch.no_grad()
    def place(r):
        for a,b,w in values:
            torch.lerp(a,b,r,out=w)
    return place


def predictions(net,t,check):
    x,y = check[t]
    logits = torch.cat([net(batch,t) for batch in x.split(64)]).double()
    return F.log_softmax(logits,dim=1),y


def past(net,t,check,teachers):
    rows = []
    for j in range(t):
        p,y = predictions(net,j,check)
        ref = teachers[j]
        ce = F.nll_loss(p,y)
        kl = ((ref-p)*ref.exp()).sum(1).mean()
        acc = (p.argmax(1)==y).double().mean()*100
        rows.append(torch.stack([ce,kl,acc]))
    return torch.stack(rows)


def differences(row,label,initial,current,ce,acc,base,pre):
    if current is None:
        metrics = (None,)*6
    else:
        delta = current-initial
        metrics = (base-ce,acc-pre,*delta.mean(0).tolist(),float(delta[:,0].max()))
    for k,x in zip(("gain","new_pp","old_ce","old_kl","old_pp","worst"),metrics,strict=True):
        row[label+"_"+k] = x


@torch.no_grad()
def measure(panel,check,stages):
    stamp = perf_counter()
    net = Network().cuda().eval()
    teachers = []
    for t,start,_,info,_ in panel.entries:
        if info["rule"]=="C":
            assert len(teachers)==t-1
            net.load_state_dict(start)
            teachers.append(predictions(net,t-1,check)[0])
    last = None
    for t,start,end,info,estimates in panel.entries:
        k = info["rule"]
        if k=="C":
            info.update({key:stages[t][key] for key in BRANCH})
        position = segment(net,t,start,end)
        if last!=t:
            initial = past(net,t,check,teachers)
            base,pre = score(net,t,check[t])
            last = t
        def loss(r):
            position(r)
            return score(net,t,check[t])[0]
        finish = loss(1.)
        info.update(check_base=base,check_end=finish)
        for level,r,train_ce in estimates:
            row = dict(seed=panel.seed,task=t+1,rule=k,level=level,train_r=r,train_ce=train_ce)
            rv = crossing(loss,base,finish,level)
            row["check_r"] = rv
            for r0,label in ((r,"raw"),(rv,"matched")):
                if r0 is None:
                    differences(row,label,initial,None,None,None,base,pre)
                else:
                    position(r0)
                    ce,acc = score(net,t,check[t])
                    diffs = past(net,t,check,teachers)
                    differences(row,label,initial,diffs,ce,acc,base,pre)
            if rv is not None:
                assert abs(row["matched_gain"]-level)<=TOL
            panel.paths.append(row)
        if k=="K":
            print("probe",panel.seed,t+1,len(panel.paths),flush=True)
    panel.entries.clear()
    torch.cuda.synchronize()
    return perf_counter()-stamp


def validate():
    torch.manual_seed(913)
    a = torch.tensor([[3.,0.],[0.,1.]],dtype=torch.double,device="cuda")
    z,m = allocate(a,None)
    assert abs(float(m.trace())-1.)<1.e-7
    assert torch.allclose(z.diag(),torch.tensor([1.,11./13],dtype=torch.double))
    net = Network().cuda()
    panel = Panel(0)
    data = torch.randn(384,3,32,32,device="cuda")
    labels = torch.randint(10,(384,),device="cuda")
    split = ((data[:256],labels[:256]),(data[256:],labels[256:]))
    panel.update(net,data[:125],0)
    start = cpu_copy(net)
    state,stage,actions = train_task(net,panel,split,0,"joint2",1,trial=True,initial_lr=.05,
                                      pairwise=True)
    assert len(actions)==2 and panel.size()<=CAP
    # Synthetic two-epoch shadows exercise all maps, restoration and scoring.
    panel.record(net,panel,0,1,split,start,state,trial=True)
    measure(panel,[split[1],split[1]],[None,stage])
    assert len(panel.ends)==6 and len(panel.paths)==18
    print("checked",panel.size(),panel.extra[0]["bytes"],flush=True)


def run(seed):
    torch.cuda.reset_peak_memory_stats()
    data,check = split_data(batches(os.environ["IMAGE_ROOT"],seed))
    panel = Panel(seed)
    t0 = perf_counter()
    raw = train_arm(seed,panel.arm,data,os.environ["IMAGE_ROOT"],folder=OUT,
                    pairwise=True,initial_lr=.05,history=panel,path_recorder=panel)
    for rows in raw.values():
        for row in rows:
            row["arm"] = "C"
    measure_seconds = measure(panel,check,raw["stages"])
    raw["seeds"][0].update(history_bytes=panel.size(),peak_bytes=torch.cuda.max_memory_allocated(),
                           shadow_seconds=panel.shadow_seconds,forecast_seconds=panel.forecast_seconds,
                           measure_seconds=measure_seconds,total_seconds=perf_counter()-t0)
    raw.update(ends=panel.ends,paths=panel.paths,history=panel.rows,extra=panel.extra)
    return raw


def verify(seed,raw):
    assert [len(raw[k]) for k in TABLES if k!="updates"]==[1,10,65,9,54,162,9]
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
