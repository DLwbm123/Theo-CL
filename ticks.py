"""Current-epoch directional constraint. See results/35/plan.md."""
import json
import os
from pathlib import Path

import torch

from run import write_csv
from sets import Network,batches,configure,guard,train_arm,train_task
from slices import run as previous_run
from panes import COLUMNS
from theo_cl.budget import Budget,CAP
from theo_cl.witness import Epoch,EXTRA
from theo_cl.step import correct

OUT = Path("outputs/35")
SEEDS = (17,18,19)
MODES = ("W","C","S","V","M","T")


def validate():
    torch.manual_seed(442)
    net = Network().cuda()
    x = torch.randn(320,3,32,32,device="cuda")
    y = torch.randint(10,(320,),device="cuda")
    history = Budget("C",lambda r:None)
    history.update(net,x[:125],0)
    solver = Epoch("W")
    _,_,actions = train_task(net,history,((x[:256],y[:256]),(x[256:],y[256:])),
                             3,"joint2",1,True,pairwise=True,initial_lr=.05,correction_fn=solver)
    assert len(actions)==2 and solver.total is None
    assert all(r["samples"]==256 and r["path_effect"]<=1.e-7 for r in actions)
    # A deliberately conflicting normal tests all three writeback paths.
    samples = [(x[i:i+128],y[i:i+128]) for i in (0,128)]
    base = net.flat()
    ref = correct(net,history,1,samples,False,pairwise=True)
    assert ref["reference"]
    chosen = net.flat()
    direction = chosen-base
    for mode in ("C","V","W"):
        net.assign(base)
        policy = Epoch(mode)
        policy.total = net.layers(direction)
        policy.samples = 1
        row = policy(net,history,1,samples,False,pairwise=True)
        assert row["conflict"] and row["retried"]==int(mode=="W")
        if mode=="C":
            assert torch.equal(chosen,net.flat())
        elif mode=="V":
            assert torch.equal(base,net.flat()) and not row["reference"]
        else:
            assert row["reference"] and abs(row["path_effect"])<=1.e-7
    print("checked",history.size(),row["path_effect"],row["q_final"],flush=True)


def run(s,mode,data,root):
    if mode in ("M","T","S"):
        return previous_run(s,mode,data,root,folder=OUT)
    torch.cuda.reset_peak_memory_stats()
    history = []
    def collect(r):
        history.append(dict(seed=s,arm=mode,**r))
    h = Budget("C",collect)
    solver = Epoch(mode)
    raw = train_arm(s,h.arm,data,root,folder=OUT,pairwise=True,initial_lr=.05,history=h,correction_fn=solver)
    assert solver.total is None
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
    if mode in ("W","C","V"):
        assert all(r["history_bytes"]<=CAP for r in raw["history"])
        assert all(r["samples"]==4750 for r in raw["updates"])
        assert mode=="C" or all(r["path_effect"]<=1.e-7 for r in raw["updates"])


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
            for r in raw["updates"]:
                for key in EXTRA:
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
