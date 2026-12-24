"""Paired endpoint progress and curvature allocation. See results/36/plan.md."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from cycles import BASE, history_bytes
from levels import Model
from panes import COLUMNS
from run import write_csv
from sets import Network, History, batches, configure, guard, train_arm, train_task
from theo_cl.budget import Budget, CAP
from theo_cl.frontier import EXTRA, Progress, acceptable, balance
from theo_cl.witness import Epoch, EXTRA as PATH_FIELDS

OUT = Path("outputs/36")
SEEDS = (20,21,22)
MODES = ("J","C","S","I","W","G")
FIELDS = EXTRA+PATH_FIELDS


def algebra():
    # Orthogonal unit slopes and a flat quadratic have an analytic solution.
    q = np.array([0.,1.,0.])
    b = np.array([-1.,0.,0.])
    flat = Model(b,np.zeros((3,3)))
    x,y,info = balance(flat,flat.free[0],q)
    assert abs(info["fraction"]-2**-.5)<3.e-10 and np.linalg.norm(x-y)<1.e-9
    # A cross term lets the optimizer use the third direction, unlike nearest projection.
    model = Model(b,np.array([[3.,0.,0.],[0.,5.,4.],[0.,4.,5.]]))
    x,y,info = balance(model,model.free[0],q)
    assert info["j_pred"]>info["i_pred"] and abs(x[2])>1.e-5
    points = np.random.default_rng(555).normal(size=(20000,3))
    points *= .03/np.linalg.norm(points,axis=1)[:,None]
    valid = points[:,1]>=0
    gain = -((points @ model.K*.5+model.b)*points).sum(1)
    objective = np.minimum(gain/model.gain,points[:,1]/.03)
    assert objective[valid].max()<=info["upper"]+1.e-8
    assert acceptable(0.,.01,.03,.03,0.,-.01,-1.)
    assert not acceptable(-.02,.01,.03,.03,0.,-.01,-1.)
    assert not acceptable(0.,.01,.03,.03,0.,-.01,1.)
    print("algebra",info["fraction"],info["inner_error"],flush=True)


def validate():
    algebra()
    torch.manual_seed(445)
    net = Network().cuda()
    x = torch.randn(448,3,32,32,device="cuda")
    y = torch.randint(10,(448,),device="cuda")
    hist = Budget("C",lambda r:None)
    hist.update(net,x[:125],0)
    _,_,events = train_task(net,hist,((x[:384],y[:384]),(x[384:],y[384:])),
                            1,"joint2",1,True,pairwise=True,initial_lr=.05,correction_fn=Progress("J"))
    assert len(events)==2 and any(r["used"] for r in events)
    batches3 = [(x[i:i+128],y[i:i+128]) for i in (0,128,256)]
    origin = net.flat()
    rows = []
    for mode in ("J","I","C"):
        net.assign(origin)
        r = Progress(mode)(net,hist,1,batches3,False,pairwise=True)
        assert r["solved"] and r["used"]==(mode!="C" and r[mode.lower()+"_valid"])
        rows.append(r)
    assert all(abs(r[k]-rows[0][k])<1.e-8 for r in rows for k in EXTRA
               if k not in ("used","probe_change"))
    print("checked",hist.size(),[r["used"] for r in rows],rows[0]["drop"],flush=True)


def run(s,mode,data,root):
    torch.cuda.reset_peak_memory_stats()
    history = []
    def collect(r):
        history.append(dict(seed=s,arm=mode,**r))
    opts = dict(folder=OUT,pairwise=True,initial_lr=.01 if mode=="G" else .05)
    if mode in ("S","G"):
        h = History(BASE[mode])
    else:
        h = Budget("C",collect)
        opts["correction_fn"] = Epoch("W") if mode=="W" else Progress(mode)
    raw = train_arm(s,h.arm,data,root,history=h,**opts)
    for group in raw.values():
        for row in group:
            row["arm"] = mode
    size = history_bytes(h) if mode in ("S","G") else h.size()
    raw["seeds"][0].update(history_bytes=size,peak_bytes=torch.cuda.max_memory_allocated())
    raw["history"] = history
    return raw


def verify(raw,s,mode):
    assert [len(raw[k]) for k in ("seeds","stages","trajectory")]==[1,10,65]
    assert all((r["seed"],r["arm"])==(s,mode) for rows in raw.values() for r in rows)
    assert all(r["initial_lr"]==(.01 if mode=="G" else .05) for r in raw["stages"])
    active = mode not in ("S","G")
    assert len(raw["history"])==(9 if active else 0) and bool(raw["updates"])==active
    assert all(r["history_bytes"]<=CAP for r in raw["history"])
    for r in raw["updates"]:
        assert not r["rotated"]
        if mode=="W":
            assert r["samples"]==4750 and r["path_effect"]<=1.e-7
        else:
            assert r["reference"]==r["solved"]
            assert r["used"]==(mode!="C" and r[mode.lower()+"_valid"])
            if r["used"]:
                assert acceptable(r["base_b"],r["drop"],r[mode.lower()+"_radius"],
                                  r["length"],r["first"],r["second"],r["q_final"])


def main():
    configure()
    OUT.mkdir(exist_ok=True,parents=True)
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
                for key in FIELDS:
                    r.setdefault(key,"")
            for k in tables:
                tables[k].extend(raw[k])
        del data
    assert [len(tables[k]) for k in ("seeds","stages","trajectory","history")]==[18,180,1170,108]
    for name,rows in tables.items():
        tmp = OUT/(name+".tmp")
        write_csv(tmp,rows)
        tmp.replace(OUT/(name+".csv"))
    print("done",guard(OUT),flush=True)


if __name__=="__main__":
    main()
