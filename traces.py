"""Study 49. Six one-pull trajectories, with offline decision comparisons."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from sections import split_data
from sets import Network, batches, configure, cpu_copy, guard, metrics, train_task
from streams import evaluate, layout
from theo_cl.budget import Budget
from theo_cl.decisions import Decisions


def run(seed, rev, path, root):
    positions, classes = layout(seed, rev)
    data, held = split_data(batches(root, seed, class_order=classes))
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = Network().cuda()
    net.head = torch.nn.ModuleList([net.head[i] for i in positions])
    stages, writes, actions, orders = [], [], [], []
    memory = Budget("C", writes.append)
    probes = Decisions()
    snapshots = [cpu_copy(net)]
    begin = perf_counter()
    for j,split in enumerate(data):
        orders.append(dict(task=j+1,block=positions[j]+1,
                           classes="/".join(map(str,classes[10*j:10*j+10]))))
        state, stage, events = train_task(net,memory,split,seed,memory.arm,j,
                                         initial_lr=.05,pairwise=True,correction_fn=probes)
        snapshots.append(state)
        assert all((r["q_final"] < 0)==bool(r["reference"]) for r in events)
        actions.extend(events)
        torch.cuda.synchronize()
        start = perf_counter()
        if j<9:
            x = split[0][0]
            ids = np.random.default_rng([seed,j,300]).choice(len(x),125,replace=False)
            memory.update(net,x[torch.as_tensor(ids,device=x.device)],j)
            assert writes[-1]["after"]==j+1
            torch.cuda.synchronize()
        stage.update(memory_seconds=perf_counter()-start)
        stages.append(stage)
        print("stage",seed,rev,j+1,stage["epochs"],stage["selection"],
              round(perf_counter()-begin,1),guard(path),flush=True)
    print("locked",seed,rev,len(probes.pending),flush=True)
    expected = sum(1+(s["epochs"]>=10) for s in stages[1:])
    assert len(probes.pending)==expected
    wall = perf_counter()-begin
    points = probes.measure(net,held)
    check = evaluate(net,snapshots,held)
    test = evaluate(net,snapshots,batches(root,seed,test=True,class_order=classes))
    results = metrics(seed,"R",test,stages)
    results.update(history_bytes=max(r["history_bytes"] for r in writes),
                   host_probe_bytes=probes.host_bytes,probe_seconds=probes.seconds,
                   evaluation_seconds=probes.measure_seconds,train_wall=wall,
                   wall_seconds=perf_counter()-begin,peak_bytes=torch.cuda.max_memory_allocated())
    tables = dict(seeds=[results],stages=stages,history=writes,orders=orders,
                  updates=actions,checks=check,trajectory=test,probes=points)
    for rows in tables.values():
        for row in rows:
            row.update(seed=seed,reverse=rev,arm="R")
    return tables


def main():
    configure()
    torch.cuda.set_per_process_memory_fraction(.105)
    slot = int(os.environ["STREAM_INDEX"])
    assert 0<=slot<6
    seed,rev = 70+slot//2,slot%2
    folder = Path(os.environ["RUN_DIR"])
    out = folder/"record.json"
    print("ready",seed,rev,torch.__version__,guard(folder),flush=True)
    if not out.exists():
        raw = run(seed,rev,folder,os.environ["IMAGE_ROOT"])
        tmp = out.with_suffix(".part")
        tmp.write_text(json.dumps(raw,allow_nan=False))
        tmp.replace(out)
    print("done",seed,rev,guard(folder),flush=True)


if __name__=="__main__":
    main()
