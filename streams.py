"""Study 47: six ten-task class orders and four paired update policies."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from sections import split_data
from sets import Network, batches, configure, cpu_copy, guard, metrics, score, train_task
from theo_cl.coordinates import Boundary
from theo_cl.shared import Shared

SEEDS = (64, 65, 66)
MODES = "CDPF"
TABLES = ("seeds", "stages", "history", "updates", "trajectory", "checks", "orders")


def layout(seed, reverse):
    order = np.random.default_rng([seed, 47]).permutation(100).reshape(10, 10)
    positions = np.arange(10)[::-1] if reverse else np.arange(10)
    return positions.tolist(), order[positions].reshape(-1).copy()


def save_pt(path, state, stage, events):
    tmp = path.with_suffix(".part")
    meta = json.dumps([stage, events], allow_nan=False)
    torch.save(dict(state=state, meta=meta), tmp)
    tmp.replace(path)


def fit_stage(net, mem, split, seed, t, cache):
    # All first tasks are identical within an order. All three corrected
    # branches additionally have zero inherited slope until write two.
    if cache is not None and cache.exists():
        ck = torch.load(cache, map_location="cpu", weights_only=True)
        state = ck["state"]
        stage, events = json.loads(ck["meta"])
        assert stage["seed"] == seed and stage["after"] == t+1 and stage["initial_lr"] == .05
        assert not t or (t == 1 and stage["arm"] == mem.arm == "joint2")
        net.load_state_dict(state)
        return state, stage, events, 1
    state, stage, events = train_task(net, mem, split, seed, mem.arm, t,
                                     initial_lr=.05, pairwise=True)
    if cache is not None:
        save_pt(cache, state, stage, events)
    return state, stage, events, 0


@torch.no_grad()
def evaluate(net, snapshots, samples):
    out = []
    for time, state in enumerate(snapshots):
        net.load_state_dict(state)
        for j in range(min(time+1, 10)):
            ce, acc = score(net, j, samples[j])
            out.append(dict(after=time, task=j+1, accuracy_pct=acc, loss=ce))
    return out


def trajectory(seed, rev, mode, base, root, positions, classes, data, held):
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = Network().cuda()
    net.head = torch.nn.ModuleList([net.head[i] for i in positions])
    records = []
    mem = (Shared(False, records.append) if mode == "F" else Boundary(mode, records))
    stages, actions, orders = [], [], []
    snapshots = [cpu_copy(net)]
    key = dict(seed=seed, reverse=rev, arm=mode)
    start = perf_counter()
    for j, split in enumerate(data):
        orders.append(dict(task=j+1, block=positions[j]+1,
                           classes="/".join(map(str, classes[10*j:10*j+10]))))
        if j and mode != "F":
            mem.activate(net)
            torch.cuda.synchronize()
        cache = base/f"{rev}.{j}.pt" if j == 0 or (j == 1 and mode != "F") else None
        state, stage, events, reused = fit_stage(net, mem, split, seed, j, cache)
        snapshots.append(state)
        for r in events:
            if r["reference"]:
                assert r["q_final"] < 0 and max(abs(r["first"]),r["second"]) <= 1.e-6
            assert not r["rotated"]
        actions.extend(events)
        torch.cuda.synchronize()
        then = perf_counter()
        if j < 9:
            x = split[0][0]
            ids = np.random.default_rng([seed,j,300]).choice(len(x),125,replace=False)
            mem.update(net, x[torch.as_tensor(ids,device=x.device)], j)
            if mode == "F":
                records[-1]["active_bytes"] = mem.size()
                records[-1]["coefficient_bytes"] = 0
            assert records[-1]["after"] == j+1
            torch.cuda.synchronize()
        stage.update(memory_seconds=perf_counter()-then, reused=reused)
        stages.append(stage)
        print("stage", seed, rev, MODES.index(mode), j+1, stage["epochs"], stage["selection"],
              stage["accepted"], round(perf_counter()-start,1), guard(base), flush=True)
    print("locked",seed,rev,MODES.index(mode),flush=True)
    peak = torch.cuda.max_memory_allocated()
    wall = perf_counter()-start
    checks = evaluate(net, snapshots, held)
    test = batches(root, seed, test=True, class_order=classes)
    traj = evaluate(net, snapshots, test)
    summary = metrics(seed, mode, traj, stages)
    summary.update(peak_bytes=peak, wall_seconds=wall,
                   history_bytes=max(r["history_bytes"] for r in records),
                   active_bytes=max(r["active_bytes"] for r in records))
    tables = dict(seeds=[summary], stages=stages, history=records, updates=actions,
                  trajectory=traj, checks=checks, orders=orders)
    for table in tables.values():
        for row in table:
            row.update(key)
    return tables


def verify(raw, seed, rev, mode):
    assert [len(raw[k]) for k in TABLES if k!="updates"] == [1,10,9,65,65,10]
    assert all((row["seed"],row["reverse"],row["arm"])==(seed,rev,mode)
               for group in raw.values() for row in group)
    assert len(raw["updates"]) == raw["seeds"][0]["corrections"]
    assert (len(raw["updates"]) > 0) == (mode != "F")
    assert all(1<=r["selection"]<=r["epochs"]<=200 for r in raw["stages"])
    for h in raw["history"]:
        assert 0 < h["history_bytes"] <= h["active_bytes"] <= 42_029_128
        if mode=="P" and h["after"]>1:
            assert h["coefficient_bytes"]>0


def main():
    configure()
    torch.cuda.set_per_process_memory_fraction(.14)
    slot = int(os.environ["STREAM_INDEX"])
    seed = SEEDS[slot]
    base, root = Path(os.environ["RUN_DIR"]), os.environ["IMAGE_ROOT"]
    print("ready",seed,torch.__version__,guard(base),flush=True)
    for n, rev in enumerate((slot%2, 1-slot%2)):
        positions, classes = layout(seed, rev)
        data, held = split_data(batches(root, seed, class_order=classes))
        offset = (slot+2*n) % len(MODES)
        for mode in MODES[offset:]+MODES[:offset]:
            path = base/f"{rev}.{MODES.index(mode)}.json"
            print("begin",seed,rev,MODES.index(mode),flush=True)
            if path.exists():
                raw = json.loads(path.read_text())
                verify(raw, seed, rev, mode)
                continue
            raw = trajectory(seed,rev,mode,base,root,positions,classes,data,held)
            verify(raw, seed, rev, mode)
            temp = path.with_suffix(".part")
            temp.write_text(json.dumps(raw,allow_nan=False))
            temp.replace(path)
            print("saved",seed,rev,MODES.index(mode),guard(base),flush=True)
        del data,held
    print("done",seed,guard(base),flush=True)


if __name__=="__main__":
    main()
