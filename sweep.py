"""Study 48. Paired routes with separate offline common-point measurements."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cycles import history_bytes
from sections import split_data
from sets import (History, Network, batches, configure, cpu_copy, guard, metrics,
                  train_task)
from streams import evaluate, fit_stage, layout
from theo_cl.budget import Budget
from theo_cl.shared import Shared

SEEDS = (67, 68, 69)
GROUPS = ("FS", "CRN")
MODES = "".join(GROUPS)


def validate(raw, seed, rev, mode):
    assert [len(raw[k]) for k in ("seeds","stages","history","checks","trajectory","orders")] == [1,10,9,65,65,10]
    assert all((r["seed"],r["reverse"],r["arm"])==(seed,rev,mode)
               for group in raw.values() for r in group)
    assert len(raw["probes"]) == (48 if mode=="C" else 0)
    assert len(raw["updates"]) == raw["seeds"][0]["corrections"]
    assert all(1<=x["selection"]<=x["epochs"]<=200 for x in raw["stages"])
    assert all(x["history_bytes"]>0 for x in raw["history"])
    assert bool(raw["updates"]) == (mode in "CR")


def trajectory(seed, rev, mode, base, root, positions, classes, data, held):
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = Network().cuda()
    net.head = torch.nn.ModuleList([net.head[i] for i in positions])
    records, stages, actions, orders = [], [], [], []
    audit = None
    if mode == "F":
        mem = Shared(False, records.append)
    elif mode == "S":
        mem = History("sgp05")
    elif mode in "CR":
        from theo_cl.readers import Probes, pull
        mem = Budget("C", records.append)
        if mode=="C":
            audit = Probes()
    else:
        from theo_cl.precision import Precision
        mem = Precision(records)
    snapshots = [cpu_copy(net)]
    start = perf_counter()
    for j, split in enumerate(data):
        orders.append(dict(task=j+1, block=positions[j]+1,
                           classes="/".join(map(str, classes[10*j:10*j+10]))))
        if mode == "N":
            state, stage, events = mem.fit(net, split, seed, j)
            reused = 0
        elif j == 0 or mode in "FS":
            cache = (base/f"{rev}.pt") if j == 0 else None
            state, stage, events, reused = fit_stage(net, mem, split, seed, j, cache)
        else:
            state, stage, events = train_task(
                net, mem, split, seed, mem.arm, j, initial_lr=.05, pairwise=True,
                correction_fn=audit if mode=="C" else pull)
            reused = 0
        snapshots.append(state)
        for r in events:
            if r["reference"]:
                assert r["q_final"] < 0
                if mode=="C":
                    assert max(abs(r["first"]),r["second"])<=1.e-6
            assert not r["rotated"]
        actions.extend(events)
        torch.cuda.synchronize()
        then = perf_counter()
        if j < 9:
            x = split[0][0]
            ids = np.random.default_rng([seed,j,300]).choice(len(x),125,replace=False)
            old = mem.blocks if audit is not None else None
            ranks = mem.update(net, x[torch.as_tensor(ids,device=x.device)], j)
            if mode=="S":
                records.append(dict(after=j+1, history_bytes=history_bytes(mem),
                                    basis_bytes=sum(a.nbytes for p in mem.spaces for a in p),
                                    ranks="/".join(map(str,ranks))))
            if audit is not None:
                audit.advance(net, old, mem)
            del old
            assert records[-1]["after"] == j+1
            torch.cuda.synchronize()
        stage.update(memory_seconds=perf_counter()-then, reused=reused)
        stages.append(stage)
        print("stage",seed,rev,MODES.index(mode),j+1,stage["epochs"],stage["selection"],
              stage["accepted"],round(perf_counter()-start,1),guard(base),flush=True)
    print("locked",seed,rev,MODES.index(mode),flush=True)
    peak = torch.cuda.max_memory_allocated()
    wall = perf_counter()-start
    probes = audit.measure(net,held) if audit is not None else []
    checks = evaluate(net, snapshots, held)
    traj = evaluate(net, snapshots, batches(root, seed, test=True, class_order=classes))
    summary = metrics(seed, mode, traj, stages)
    summary.update(peak_bytes=peak, wall_seconds=wall,
                   history_bytes=max(r["history_bytes"] for r in records),
                   extra_seconds=audit.seconds if audit is not None else 0.,
                   extra_host_bytes=audit.host_bytes if audit is not None else 0,
                   measure_seconds=audit.measure_seconds if audit is not None else 0.)
    tables = dict(seeds=[summary], stages=stages, history=records, updates=actions,
                  trajectory=traj, checks=checks, orders=orders, probes=probes)
    for table in tables.values():
        for row in table:
            row.update(seed=seed,reverse=rev,arm=mode)
    return tables


def main():
    configure()
    torch.cuda.set_per_process_memory_fraction(.17)
    slot = int(os.environ["STREAM_INDEX"])
    phase = int(os.environ["STREAM_PHASE"])
    group = GROUPS[phase]
    seed = SEEDS[slot]
    base, root = Path(os.environ["RUN_DIR"]), os.environ["IMAGE_ROOT"]
    print("ready",seed,torch.__version__,phase,guard(base),flush=True)
    for n, rev in enumerate((slot%2, 1-slot%2)):
        positions, classes = layout(seed, rev)
        data, held = split_data(batches(root, seed, class_order=classes))
        off = (slot+n) % len(group)
        for mode in group[off:]+group[:off]:
            path = base/f"{rev}.{MODES.index(mode)}.json"
            print("begin",seed,rev,MODES.index(mode),flush=True)
            if path.exists():
                validate(json.loads(path.read_text()),seed,rev,mode)
                continue
            raw = trajectory(seed,rev,mode,base,root,positions,classes,data,held)
            validate(raw,seed,rev,mode)
            tmp = path.with_suffix(".part")
            tmp.write_text(json.dumps(raw,allow_nan=False))
            tmp.replace(path)
            print("saved",seed,rev,MODES.index(mode),guard(base),flush=True)
        del data,held
    print("done",seed,phase,guard(base),flush=True)


if __name__=="__main__":
    main()
