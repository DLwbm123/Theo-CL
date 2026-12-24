"""Offline matched progress on segments between locked task solutions."""
from math import isfinite
from time import perf_counter

import torch

from .vision import Network

LEVELS = (.50,1.,1.25)
WEIGHTS = (0.,.25,.50,.75,1.)
TOL = 1.e-5


@torch.no_grad()
def coefficients(net,history,start,end,other):
    # Project the historical quadratic once, while its task-boundary state is available.
    origin = net.flat().double()
    net.load_state_dict(start)
    anchor = net.flat().double()
    delta = origin-anchor
    net.load_state_dict(other)
    v = net.flat().double()-anchor
    net.load_state_dict(end)
    g = history.gradient(net,anchor,True)
    a = history.gradient(net,delta,False)
    b = history.gradient(net,v,False)
    quad = (float(g@delta),float(g@v),float(delta@a),float(v@b),float(.5*(delta@b+v@a)))
    if not all(map(isfinite,quad)) or min(quad[2:4])< -1.e-7:
        raise ArithmeticError("invalid restricted curvature")
    return quad


def terms(quad,a):
    g1,g2,h11,h22,h12 = quad
    b = 1.-a
    return a*g1+b*g2,.5*(a*a*h11+b*b*h22+2.*a*b*h12)


def crossing(function,base,endpoint,level):
    # Only bracketed targets count. Bisection need not recover the first crossing.
    if base-endpoint<level:
        return None
    lo,hi = 0.,1.
    for _ in range(23):
        t = (lo+hi)*.5
        if base-function(t)>=level:
            hi = t
        else:
            lo = t
    return hi


class Paths:
    def __init__(self,mode):
        self.mode = mode
        self.entries = []
        self.main_peak = 0
        self.fork_peak = 0
        self.fork_seconds = 0.

    def record(self,net,history,seed,task,split,start,end):
        from sets import train_task
        branch = None
        quad = (0.,)*5
        epochs = selected = 0
        if self.mode=="C":
            # The shadow run has only current data, the same start, and read-only step maps.
            # It cannot change the live model, scheduler, historical arrays or RNG stream.
            torch.cuda.synchronize()
            self.main_peak = max(self.main_peak,torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            stamp = perf_counter()
            with torch.random.fork_rng(devices=[0]):
                shadow = Network().cuda()
                shadow.load_state_dict(start)
                branch,stage,actions = train_task(shadow,history,split,seed,"ridge",task,
                                                   pairwise=True,initial_lr=.05)
                assert not actions
                epochs,selected = stage["epochs"],stage["selection"]
                shadow.load_state_dict(end)
                assert torch.equal(shadow.flat(),net.flat())
                quad = coefficients(shadow,history,start,end,branch)
                del shadow
            torch.cuda.synchronize()
            self.fork_seconds += perf_counter()-stamp
            self.fork_peak = max(self.fork_peak,torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()
        self.entries.append((task,start,end,branch,quad,epochs,selected))

    @torch.no_grad()
    def measure(self,raw,seed,data):
        from sets import score
        # The entire primary run, including test measurements, must be locked first.
        assert len(raw["trajectory"])==65 and len(self.entries)==9
        self.main_peak = max(self.main_peak,torch.cuda.max_memory_allocated())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        stamp = perf_counter()
        net = Network().cuda()
        rows = []
        def old(task):
            stats = [score(net,j,data[j][1]) for j in range(task)]
            return tuple(sum(v)/task for v in zip(*stats))
        for task,start,end,branch,quad,epochs,selected in self.entries:
            net.load_state_dict(start)
            valid = data[task][1]
            base,pre = score(net,task,valid)
            prev,prev_acc = old(task)
            keys = ["body."+str(i)+".weight" for i in range(5)]+[f"head.{task}.weight"]
            weights = net.weights()+[net.head[task].weight]
            assert all(torch.equal(start[k],end[k]) and
                       (branch is None or torch.equal(start[k],branch[k])) for k in start if k not in keys)
            init = [start[k].cuda() for k in keys]
            one = [end[k].cuda() for k in keys]
            two = [branch[k].cuda() for k in keys] if branch is not None else one
            for alpha in WEIGHTS if branch is not None else (1.,):
                goal = [torch.lerp(b,a,alpha) for a,b in zip(one,two,strict=True)]
                lin,half = terms(quad,alpha)
                squared = sum(float((w.double()-z.double()).square().sum()) for z,w in zip(init[:-1],goal[:-1]))
                def place(t):
                    for w,a,b in zip(weights,init,goal,strict=True):
                        torch.lerp(a,b,t,out=w)
                    return score(net,task,valid)
                final,after = place(1.)
                if alpha==1.:
                    assert abs(final-raw["stages"][task]["validation_loss"])<1.e-6
                finish,finish_acc = old(task)
                for level in LEVELS:
                    t = crossing(lambda z:place(z)[0],base,final,level)
                    if t is None:
                        t = 0.
                        new,acc,prior,prior_acc = base,pre,prev,prev_acc
                    else:
                        new,acc = place(t)
                        prior,prior_acc = old(task)
                        if abs(base-new-level)>TOL:
                            raise ArithmeticError(("crossing residual",task,alpha,level,base-new))
                    rows.append(dict(seed=seed,arm=self.mode,task=task+1,alpha=alpha,level=level,
                                     matched=int(t>0),fraction=t,base_ce=base,base_pct=pre,
                                     endpoint_ce=final,endpoint_pct=after,current_ce=new,current_pct=acc,
                                     prior_ce=prev,prior_pct=prev_acc,endpoint_old_ce=finish,
                                     endpoint_old_pct=finish_acc,matched_old_ce=prior,matched_old_pct=prior_acc,
                                     old_change=prior-prev,old_acc_change=prior_acc-prev_acc,
                                     movement2=squared*t*t,linear=lin,half_quad=half,
                                     proxy=t*lin+t*t*half,fork_epochs=epochs,fork_selection=selected))
            print("probe",seed,task+1,len(rows),flush=True)
        torch.cuda.synchronize()
        raw["seeds"][0].update(peak_bytes=self.main_peak,fork_seconds=self.fork_seconds,
                               fork_peak_bytes=self.fork_peak,probe_seconds=perf_counter()-stamp,
                               probe_peak_bytes=torch.cuda.max_memory_allocated())
        raw["paths"] = rows
        self.entries.clear()
