"""Full trajectories and matched new-task validation gains. See results/37/plan.md."""
import json
import os
from pathlib import Path

import torch

from cycles import BASE, history_bytes
from panes import COLUMNS
from run import write_csv
from sets import Network,History,batches,configure,guard,train_arm,cpu_copy,train_task,score
from theo_cl.budget import Budget,CAP
from theo_cl.shared import Shared
from theo_cl.segments import Paths,coefficients,crossing,terms,TOL

OUT = Path("outputs/37")
SEEDS = (23,24,25,26,27)
MODES = ("C","S","F","G")


def validate():
    assert crossing(lambda v:3.-v,3.,2.,1.25) is None
    assert abs(crossing(lambda v:3.-v*v,3.,2.,.5)-2**-.5)<2.e-7
    torch.manual_seed(813)
    net = Network().cuda()
    x = torch.randn(320,3,32,32,device="cuda")
    y = torch.randint(10,(320,),device="cuda")
    history = Budget("C",lambda r:None)
    history.update(net,x[:125],0)
    start = cpu_copy(net)
    base = net.flat()
    split = ((x[:256],y[:256]),(x[256:],y[256:]))
    final,stage,changes = train_task(net,history,split,0,"joint2",1,True,
                                     pairwise=True,initial_lr=.05)
    assert len(changes)==2 and any(r["reference"] for r in changes)
    d = net.flat().double()-base.double()
    net.load_state_dict(start)
    other,_,_ = train_task(net,history,split,0,"ridge",1,True,pairwise=True,initial_lr=.05)
    v = net.flat().double()-base.double()
    net.load_state_dict(final)
    quad = coefficients(net,history,start,final,other)
    lin,half = terms(quad,.25)
    z = .64*(.25*d+.75*v)
    direct = float((history.gradient(net,base,True)+.5*history.gradient(net,z,False))@z)
    assert abs(.64*lin+.64**2*half-direct)<1.e-6*(1.+abs(direct))
    with torch.no_grad():
        for k,w in net.named_parameters():
            if k.startswith("body.") or k=="head.1.weight":
                torch.lerp(start[k].cuda(),final[k].cuda(),1.,out=w)
    assert abs(score(net,1,split[1])[0]-stage["validation_loss"])<1.e-6
    print("checked",history.size(),direct,lin,half,flush=True)


def run(s,mode,data,root):
    torch.cuda.reset_peak_memory_stats()
    rows = []
    def collect(r):
        rows.append(dict(seed=s,arm=mode,**r))
    if mode=="C":
        h = Budget("C",collect)
    elif mode=="F":
        h = Shared(False,collect)
    else:
        h = History(BASE[mode])
    paths = Paths(mode)
    raw = train_arm(s,h.arm,data,root,folder=OUT,pairwise=True,initial_lr=.01 if mode=="G" else .05,
                    history=h,path_recorder=paths)
    for group in raw.values():
        for row in group:
            row["arm"] = mode
    size = history_bytes(h) if mode in ("S","G") else h.size()
    raw["seeds"][0].update(history_bytes=size)
    raw["history"] = rows
    paths.measure(raw,s,data)
    return raw


def verify(raw,s,mode):
    assert [len(raw[k]) for k in ("seeds","stages","trajectory")]==[1,10,65]
    assert all((r["seed"],r["arm"])==(s,mode) for rows in raw.values() for r in rows)
    assert all(r["initial_lr"]==(.01 if mode=="G" else .05) for r in raw["stages"])
    assert len(raw["history"])==(9 if mode in ("C","F") else 0)
    assert bool(raw["updates"])==(mode=="C")
    assert not any(r["rotated"] for r in raw["updates"])
    assert all(r["history_bytes"]<=CAP for r in raw["history"])
    assert len(raw["paths"])==(135 if mode=="C" else 27)
    for r in raw["paths"]:
        assert r["matched"]==int(r["base_ce"]-r["endpoint_ce"]>=r["level"])
        if r["matched"]:
            assert abs(r["base_ce"]-r["current_ce"]-r["level"])<=TOL


def main():
    configure()
    OUT.mkdir(exist_ok=True,parents=True)
    print("start",guard(OUT),flush=True)
    validate()
    root = os.environ["IMAGE_ROOT"]
    tables = {k:[] for k in ("seeds","stages","trajectory","updates","history","paths")}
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
    assert [len(tables[k]) for k in ("seeds","stages","trajectory","history","paths")]==[20,200,1300,90,1080]
    for name,rows in tables.items():
        tmp = OUT/(name+".tmp")
        write_csv(tmp,rows)
        tmp.replace(OUT/(name+".csv"))
    print("done",guard(OUT),flush=True)


if __name__=="__main__":
    main()
