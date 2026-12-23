"""Collect frozen states on the unmodified single-step training path."""
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from engine import fit, views
from panels import factors, groups
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

OUT = Path("outputs/27")
SEEDS = (8, 9, 10)
SITES = (1, 68, 135, 203, 270)


def guard():
    used = sum(p.stat().st_blocks*512 for p in OUT.rglob("*") if p.is_file())
    if used >= 500_000_000:
        raise RuntimeError("output budget")
    return used


def setup():
    OUT.mkdir(exist_ok=True, parents=True)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected one visible device")
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    if visible.startswith("GPU-") and str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") != visible[4:]:
        raise RuntimeError("device mismatch")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    with np.load(CACHE, allow_pickle=False) as f:
        X = (f["x_train"].reshape(60000,784).astype(np.float32)/255.-.1307)/.3081
        y = f["y_train"]
    return X, y


@torch.no_grad()
def collect(s, X, y):
    t0 = perf_counter()
    target = one_hot(torch.as_tensor(y,device="cuda",dtype=torch.long),10).float()
    w = torch.as_tensor(np.concatenate([a.flatten() for a in initialize(s)]),device="cuda")
    hist = Matched("ridge",views(w))
    frozen, records, seconds = [], [], []
    for t,perm in enumerate(permutations(s)[:3]):
        start = perf_counter()
        x = torch.as_tensor(inputs(X,perm),device=w.device)
        order, ids = groups(s,t,len(y))
        order = torch.as_tensor(order,device=w.device)
        assert order.shape==(5400,5,10)
        prev = 0
        for block in SITES if t else (270,):
            fit(x,target,w,order[20*prev:20*block],None,None,
                filters=hist.maps if t else None)
            prev = block
            if t:
                frozen.append(w.clone())
        if t < 2:
            selected = x.index_select(0,torch.as_tensor(ids[0],device=x.device))
            hist.append(views(w),selected)
            m = factors(w,selected)
            records.append((m.anchor,[(S,R) for S,_,R,_ in m.blocks]))
        torch.cuda.synchronize()
        seconds.append(perf_counter()-start)
        print("stage",s,t+1,len(frozen),round(seconds[-1],2),guard(),flush=True)
    assert len(frozen)==10 and len(records)==2
    data = dict(states=torch.stack(frozen).cpu(),seconds=seconds,
                records=[(w.cpu(),[(S.cpu(),R.cpu()) for S,R in layers]) for w,layers in records])
    tmp = OUT/f"{s}.tmp"
    torch.save(data,tmp)
    tmp.replace(OUT/f"{s}.pt")
    print("locked",s,round(perf_counter()-t0,2),guard(),flush=True)


if __name__ == "__main__":
    X,y=setup()
    for s in SEEDS:
        if not (OUT/f"{s}.pt").is_file():
            collect(s,X[6000:],y[6000:])
    print("done",torch.cuda.max_memory_allocated(),flush=True)
