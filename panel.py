"""Counterfactual three-dimensional search versus one full-trunk direction."""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from mesh import SEEDS, Trial, run, write
from run import write_csv
from sections import split_data
from sets import Network, batches, configure, guard, train_task
from theo_cl.budget import CAP
from theo_cl.lift import Lift, LiftMemory
from theo_cl.slopes import Choice

OUT = Path(os.getenv("RUN_DIR","outputs/44"))
FIRST = Path(os.getenv("FIRST_DIR","outputs/43"))
COUNTS = dict(seeds=1,stages=5,updates=32,checks=5,history=4,probes=32,details=112)


class Paired(Trial):
    def __init__(self,arm):
        super().__init__(arm)
        self.rule = Lift()
        self.other = Choice(False)
        self.compare = ("D","E")

    def compare_at(self,t):
        return True

    @torch.no_grad()
    def audit(self,net,seed,check):
        probes,details = super().audit(net,seed,check)
        for row,(_,_,_,_,_,action,other) in zip(probes,self.shadows,strict=True):
            row.update(E_gap=other["kkt"], D_gap=action["kkt"])
            for name in ("norm_h","full_rate","restricted_rate","slope_error",
                         "new_component","expanded"):
                row[name] = action[name]
        return probes,details


def validate():
    torch.manual_seed(104)
    x = torch.randn(512,3,32,32,device="cuda")
    y = torch.randint(10,(512,),device="cuda")
    net = Network().cuda()
    h = LiftMemory(lambda row:None)
    for t in range(2):
        write(h,net,381,t,(x,y))
    dense = torch.stack([torch.cat([(l[i].double()@r[i].double().T).flatten()
                                    for l,r in h.factors]) for i in range(2)])
    np.testing.assert_allclose(h.inner(),(dense@dense.T).cpu().numpy(),atol=1e-10)
    v = torch.zeros_like(dense[0])
    h.mixture(net,[.3,-.8],v)
    torch.testing.assert_close(v,.3*dense[0]-.8*dense[1],rtol=1e-9,atol=1e-12)
    rule = Paired("D")
    rule.epoch = 0
    _,_,events = train_task(net,h,((x[:384],y[:384]),(x[384:],y[384:])),0,h.arm,2,
                            trial=True,correction_fn=rule,pairwise=True,initial_lr=.05)
    assert any(r["reference"] and r["robust"]<0 for r in events)
    assert all(r["slope_error"]<=1e-6 for r in events)
    print("checked",h.size(),guard(OUT),flush=True)


def verify(raw,seed):
    assert {k:len(v) for k,v in raw.items()}==COUNTS
    for group in raw.values():
        for row in group:
            assert row["seed"]==seed and row.get("arm","D")=="D"
            assert all(math.isfinite(v) for v in row.values() if isinstance(v,(float,int)))
    assert all(r["history_bytes"]<=CAP for r in raw["history"])
    assert all(r["slope_error"]<=1e-6 for r in raw["updates"])
    for r in raw["updates"]:
        if r["reference"]:
            assert r["q_final"]<0 and r["robust"]<0 and r["length"]<=.0300001
            assert max(abs(r["first"]),r["second"])<=1e-6 and r["kkt"]<=1e-5


def main():
    configure()
    OUT.mkdir(parents=True,exist_ok=True)
    print("start",guard(OUT),flush=True)
    validate()
    tables = {k:[] for k in COUNTS}
    for seed in SEEDS:
        path = OUT/f"{seed}-0.json"
        if path.exists():
            raw = json.loads(path.read_text())
        else:
            data,check = split_data(batches(os.environ["IMAGE_ROOT"],seed)[:5])
            raw = run(seed,"D",data,check,output=OUT,first=FIRST,trial=Paired,
                      memory=LiftMemory,labels=("D",))
            del data,check
        verify(raw,seed)
        if not path.exists():
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(raw,allow_nan=False))
            tmp.replace(path)
            print("saved",seed,guard(OUT),flush=True)
        for k,rows in raw.items():
            tables[k].extend(rows)
    for k,rows in tables.items():
        tmp = OUT/(k+".tmp")
        write_csv(tmp,rows)
        tmp.replace(OUT/(k+".csv"))
    print("done",guard(OUT),flush=True)


if __name__=="__main__":
    main()
