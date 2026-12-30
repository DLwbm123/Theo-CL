"""Five-task paired screen with an isolated, post-selection audit of common states."""
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from depths import residual
from run import write_csv
from sections import split_data
from sets import Network, batches, configure, cpu_copy, guard, score, train_task
from theo_cl.budget import Budget, CAP
from theo_cl.slopes import Choice, Memory
from theo_cl.step import correct

OUT = Path(os.getenv("RUN_DIR","outputs/43"))
SEEDS = (48,49,50)
ARMS = ("E","P","C")
COUNTS = dict(seeds=1, stages=5, updates=32, history=4, checks=5)
EXTRA = dict(probes=9, details=36)


def mean(values):
    return float(np.mean(list(values)))


def write(history, net, seed, task, train):
    x,y = train
    ids = np.random.default_rng([seed,task,300]).choice(len(x),125,replace=False)
    ids = torch.as_tensor(ids,device=x.device)
    sample = x[ids]
    if isinstance(history,Memory):
        grad = residual(net,task,(sample,y[ids]))
        return history.write(net,sample,task,grad)
    return history.update(net,sample,task)


class Trial:
    def __init__(self, arm):
        self.arm = arm
        self.rule = None if arm=="C" else Choice(arm=="P")
        self.other = Choice(True)
        self.compare = ("E","P")
        self.shadows = []
        self.extra = 0.

    def compare_at(self,t):
        return self.arm=="E" and t>=2 and self.epoch in (2,5,8)

    def __call__(self, net, history, t, data, rotate, *, pairwise):
        self.epoch += 1
        shadow = self.compare_at(t)
        if shadow:
            then = perf_counter()
            before = cpu_copy(net)
            other = correct(net,history,t,data,False,choice=self.other)
            alt = net.flat().cpu()
            net.load_state_dict(before)
            torch.cuda.synchronize()
            self.extra += perf_counter()-then
        record = correct(net,history,t,data,rotate,pairwise=pairwise,choice=self.rule)
        if shadow:
            then = perf_counter()
            self.shadows.append((t,self.epoch,before,net.flat().cpu(),alt,record,other))
            torch.cuda.synchronize()
            self.extra += perf_counter()-then
        return record

    @torch.no_grad()
    def audit(self, net, seed, check):
        probes,details = [],[]
        for t,e,before,actual,alt,left,right in self.shadows:
            net.load_state_dict(before)
            init = net.flat()
            results = []
            for vector in (init,actual,alt):
                net.assign(vector.cuda())
                results.append(np.array([score(net,k,check[k]) for k in range(t+1)]))
            key = dict(seed=seed, task=t+1, epoch=e)
            row = dict(key, distance=float((actual-alt).double().norm()))
            for mode,vals,action in zip(self.compare,results[1:],(left,right),strict=True):
                delta = vals-results[0]
                row.update({mode+"_"+k:v for k,v in dict(
                    worst=delta[:-1,0].max(), old=delta[:-1,0].mean(),
                    old_pp=delta[:-1,1].mean(), new=delta[-1,0], new_pp=delta[-1,1],
                    accepted=action["reference"], code=action["code"],
                    cancellation=action["cancellation"] if action["reference"] else 0.,
                    q=action["q_final"], length=action["length"]).items()})
            probes.append(row)
            for j,items in enumerate(zip(*results,strict=True)):
                line = dict(key, measured=j+1)
                for mode,(loss,acc) in zip(("start",*self.compare),items,strict=True):
                    line.update({mode+"_ce":loss,mode+"_pct":acc})
                details.append(line)
        return probes,details


def validate():
    torch.manual_seed(318)
    net = Network().cuda()
    x = torch.randn(512,3,32,32,device="cuda")
    y = torch.randint(10,(512,),device="cuda")
    h = Memory(lambda _: None)
    for t in range(2):
        write(h,net,918,t,(x,y))
        v = torch.randn_like(net.flat(),dtype=torch.double)
        direct = torch.stack([sum((w.flatten(1)*(a[i].double()@b[i].double().T)).sum()
                                  for w,(a,b) in zip(net.layers(v),h.factors,strict=True))
                              for i in range(t+1)])
        np.testing.assert_allclose(h.project(net,[v])[:,0],direct.cpu().numpy(),atol=1e-9)
        trial = Trial("E")
        trial.epoch = 0
        _,_,events = train_task(net,h,((x[:384],y[:384]),(x[384:],y[384:])),
                                0,h.arm,t+1,trial=True,correction_fn=trial,
                                pairwise=True,initial_lr=.05)
        assert any(r["reference"] and r["robust"]<0 for r in events)
        assert all(r["kkt"]<=1e-5 for r in events)
    print("checked",h.size(),guard(OUT),flush=True)


def run(seed,arm,data,check,*,output=OUT,first=OUT,trial=Trial,memory=Memory,labels=ARMS):
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = Network().cuda()
    history,stages,actions = [],[],[]
    reporter = lambda r: history.append(dict(seed=seed,arm=arm,**r))
    h = Budget("C",reporter) if arm=="C" else memory(reporter)
    states = [cpu_copy(net)]
    rule = trial(arm)
    path = first/f"{seed}-first.pt"
    if first!=output and not path.is_file():
        raise FileNotFoundError("shared first task required")
    for t,split in enumerate(data):
        rule.epoch = 0
        if t==0 and path.exists():
            cached = torch.load(path,map_location="cpu",weights_only=True)
            state,stage,events = cached["state"],cached["stage"],[]
            net.load_state_dict(state)
        else:
            state,stage,events = train_task(net,h,split,seed,h.arm,t,correction_fn=rule,
                                           initial_lr=.05,pairwise=True,epochs=8 if t else 16)
            if t==0:
                torch.save(dict(state=state,stage=stage),path.with_suffix(".part"))
                path.with_suffix(".part").replace(path)
        states.append(state)
        for event in events:
            event["arm"] = arm
            if arm=="C":
                event.update(Choice.blank())
        actions.extend(events)
        then = perf_counter()
        if t<len(data)-1:
            write(h,net,seed,t,split[0])
        torch.cuda.synchronize()
        stage.update(arm=arm,memory_seconds=perf_counter()-then)
        stages.append(stage)
        print("stage",seed,labels.index(arm),t+1,stage["selection"],stage["accepted"],
              round(stage["fit_seconds"],2),guard(output),flush=True)
    print("locked",seed,labels.index(arm),flush=True)
    peak = torch.cuda.max_memory_allocated()
    checks = []
    for t,batch in enumerate(check):
        row = dict(seed=seed,arm=arm,task=t+1)
        for k,j in (("before",t),("acquired",t+1),("final",len(data))):
            net.load_state_dict(states[j])
            loss,pct = score(net,t,batch)
            row.update({k+"_ce":loss,k+"_pct":pct})
        checks.append(row)
    probes,details = rule.audit(net,seed,check)
    info = dict(seed=seed,arm=arm,final_pct=mean(r["final_pct"] for r in checks),
                acquired_pct=mean(r["acquired_pct"] for r in checks),
                gain_pp=mean(r["acquired_pct"]-r["before_pct"] for r in checks),
                bwt_pp=mean(r["final_pct"]-r["acquired_pct"] for r in checks[:-1]),
                damage_ce=mean(r["final_ce"]-r["acquired_ce"] for r in checks[:-1]),
                worst_ce=max(r["final_ce"]-r["acquired_ce"] for r in checks[:-1]),
                accepted=sum(r["reference"] for r in actions),
                fit_seconds=sum(s["fit_seconds"] for s in stages)-rule.extra,
                correction_seconds=sum(s["correction_seconds"] for s in stages)-rule.extra,
                memory_seconds=sum(s["memory_seconds"] for s in stages),
                audit_overhead=rule.extra,history_bytes=max(r["history_bytes"] for r in history),
                peak_bytes=peak)
    for r in history:
        for key in ("slope_bytes","slope_rank","write_energy"):
            r.setdefault(key,0)
    return dict(seeds=[info],stages=stages,updates=actions,history=history,
                checks=checks,probes=probes,details=details)


def verify(raw,seed,arm):
    counts = dict(COUNTS,**EXTRA) if arm=="E" else dict(COUNTS,probes=0,details=0)
    assert {k:len(v) for k,v in raw.items()}==counts
    for group in raw.values():
        for row in group:
            assert row["seed"]==seed and row.get("arm",arm)==arm
            assert all(math.isfinite(v) for v in row.values() if isinstance(v,(int,float)))
    assert all(r["history_bytes"]<=CAP for r in raw["history"])
    for r in raw["updates"]:
        if r["reference"]:
            assert r["q_final"]<0 and max(abs(r["first"]),r["second"])<=1e-6
            assert r["length"]<=.0300001 and r["kkt"]<=1e-5
            if arm!="C":
                assert r["robust"]<0 and r["cancellation"]>=-1e-12


def main():
    configure()
    OUT.mkdir(parents=True,exist_ok=True)
    print("start",guard(OUT),torch.__version__,np.__version__,flush=True)
    validate()
    tables = {k:[] for k in (*COUNTS,*EXTRA)}
    for i,seed in enumerate(SEEDS):
        data,check = split_data(batches(os.environ["IMAGE_ROOT"],seed)[:5])
        for arm in ARMS[i:]+ARMS[:i]:
            path = OUT/f"{seed}-{ARMS.index(arm)}.json"
            if path.exists():
                raw = json.loads(path.read_text())
            else:
                raw = run(seed,arm,data,check)
            verify(raw,seed,arm)
            if not path.exists():
                tmp = path.with_suffix(".part")
                tmp.write_text(json.dumps(raw,allow_nan=False))
                tmp.replace(path)
                print("saved",seed,ARMS.index(arm),guard(OUT),flush=True)
            for k,group in raw.items():
                tables[k].extend(group)
        del data,check
    for k,group in tables.items():
        tmp = OUT/(k+".tmp")
        write_csv(tmp,group)
        tmp.replace(OUT/(k+".csv"))
    print("done",guard(OUT),flush=True)


if __name__=="__main__":
    main()
