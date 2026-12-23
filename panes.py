"""Bounded predictive curvature for ten CIFAR-100 tasks. See results/34/plan.md."""
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from run import write_csv
from sets import Network, batches, configure, guard, train_arm, train_task
from slices import COLUMNS as PRIOR_FIELDS, run as previous_run
from theo_cl.budget import (Budget, CAP, affine, allocate, compress, energy, error2,
                            materialize, product, spectrum)

OUT = Path("outputs/34")
SEEDS = (14,15,16)
MODES = ("C","S","M","U","D","T")
EXTRA = ("trace_error","error_opt","error_uniform")+tuple(f"rank_{i}" for i in range(10))
COLUMNS = PRIOR_FIELDS + EXTRA


def algebra():
    # Check the threshold search against enumeration, then check both matrix identities.
    dims = (3,4,5,3)
    rng = np.random.default_rng(714)
    specs = []
    full = []
    for n in dims:
        x = torch.from_numpy(rng.standard_normal((n,n)))
        a = x @ x.T
        a = a/a.trace()
        full.append(a)
        specs.append(spectrum(a,1.))
    curves = [energy(x) for x,_ in specs]
    choices = list(itertools.product(*(range(n) for n in dims)))
    for budget in (0,7,19,25,60):
        best = allocate(curves,budget)
        def cost(tup):
            return sum(k*n for k,n in zip(tup,dims))
        assert cost(best)<=budget
        brute = min(error2(curves,q) for q in choices if cost(q)<=budget)
        assert abs(error2(curves,best)-brute) < 1.e-11
    w = torch.from_numpy(rng.standard_normal(dims[:2]))
    old = None
    for order in ((0,0),(1,2),(2,3)):
        pair = tuple(compress(specs[i],r,w) for i,r in enumerate(order))
        a,b = [materialize(side) for side in pair]
        torch.testing.assert_close(a.trace(),full[0].trace())
        torch.testing.assert_close(b.trace(),full[1].trace())
        torch.testing.assert_close(product(pair,w),a @ w @ b)
        exact = torch.kron(full[0],full[1])
        gap = (exact-torch.kron(a,b)).square().sum()/exact.square().sum()
        assert abs(float(gap)-error2(curves[:2],order)) < 1.e-11
        value,norms = affine(old,pair,w,False)
        assert norms[-1]<1.e-22
        reset,check = affine(old,pair,w,True)
        assert check[1]==check[2]
        torch.testing.assert_close(reset,product(pair,w))
        old = (*pair,value)
        w = w+.25


def validate():
    algebra()
    print("algebra",CAP,flush=True)
    torch.manual_seed(442)
    net = Network().cuda()
    x = torch.randn(320,3,32,32,device="cuda")
    y = torch.randint(10,(320,),device="cuda")
    rows = []
    h = Budget("C", rows.append)
    h.update(net,x[:125],0)
    assert not h.gradient(net,net.flat(),True).any()
    _,_,actions = train_task(net,h,((x[:256],y[:256]),(x[256:],y[256:])),
                             3,"joint2",1,True,pairwise=True,initial_lr=.05)
    assert any(r["reference"] for r in actions)
    h.update(net,x[125:250],1)
    assert len(rows)==2 and all(r["history_bytes"]<=CAP for r in rows)
    print("checked",len(actions),h.size(),rows[-1]["error_opt"],rows[-1]["error_uniform"],flush=True)


def run(s,mode,data,root):
    if mode in ("M","T","S"):
        return previous_run(s,mode,data,root,folder=OUT)
    torch.cuda.reset_peak_memory_stats()
    history = []
    def collect(r):
        history.append(dict(seed=s,arm=mode,**r))
    h = Budget(mode,collect)
    raw = train_arm(s,h.arm,data,root,folder=OUT,pairwise=True,initial_lr=.05,history=h)
    for group in raw.values():
        for r in group:
            r["arm"] = mode
    raw["seeds"][0].update(history_bytes=h.size(),peak_bytes=torch.cuda.max_memory_allocated())
    raw["history"] = history
    return raw


def verify(raw,s,mode):
    assert [len(raw[k]) for k in ("seeds","stages","trajectory")]==[1,10,65]
    assert all((r["seed"],r["arm"])==(s,mode) for rows in raw.values() for r in rows)
    assert all(r["initial_lr"]==.05 for r in raw["stages"])
    assert bool(raw["updates"]) == (mode!="S")
    assert not any(r["rotated"] for r in raw["updates"])
    assert len(raw["history"])==(0 if mode=="S" else 9)
    if mode in ("C","D","U"):
        assert all(r["history_bytes"]<=CAP for r in raw["history"])
        if mode=="U":
            assert all(r["history_bytes"]==CAP for r in raw["history"])


def main():
    configure()
    OUT.mkdir(exist_ok=True, parents=True)
    print("start",guard(OUT),flush=True)
    validate()
    root = os.environ["IMAGE_ROOT"]
    tables = {k:[] for k in ("seeds","stages","trajectory","updates","history")}
    for i,s in enumerate(SEEDS):
        data = batches(root,s)
        for mode in MODES[i:]+MODES[:i]:
            j = MODES.index(mode)
            path = OUT / f"{s}-{j}.json"
            if path.is_file():
                raw = json.loads(path.read_text())
            else:
                print("begin",s,j,flush=True)
                raw = run(s,mode,data,root)
            verify(raw,s,mode)
            if not path.exists():
                tmp = path.with_suffix(".part")
                tmp.write_text(json.dumps(raw,allow_nan=False))
                tmp.replace(path)
                print("saved",s,j,guard(OUT),torch.cuda.max_memory_allocated(),flush=True)
            for r in raw["history"]:
                for key in COLUMNS:
                    r.setdefault(key,"")
            for k in tables:
                tables[k].extend(raw[k])
        del data
    assert [len(tables[k]) for k in ("seeds","stages","trajectory","history")]==[18,180,1170,135]
    for name,rows in tables.items():
        tmp = OUT / (name+".tmp")
        write_csv(tmp,rows)
        tmp.replace(OUT/(name+".csv"))
    print("done", guard(OUT), flush=True)


if __name__=="__main__":
    main()
