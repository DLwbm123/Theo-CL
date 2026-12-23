"""Three paired trajectories and read-only probes at the first epoch of each new task."""
from pathlib import Path
from time import perf_counter
from statistics import mean
import json
import os

import torch

from run import write_csv
from sets import Network, batches, configure, cpu_copy, guard, score, train_arm
from theo_cl.arc import Selector, common_direction
from theo_cl.vision import History

OUT = Path("outputs/29")
SEEDS = (3, 4, 5)
MODES = ("R", "P", "C")


def check():
    # Two known max-min directions, including an exact conflict.
    a, b, u = torch.eye(3, dtype=torch.double, device="cuda")
    v, _, value = common_direction(torch.stack([a, 2*b]), u)
    torch.testing.assert_close(v, -(a+b)/2**.5)
    assert abs(value-2**-.5) < 1e-12
    assert common_direction(torch.stack([a, -a]), u) is None
    torch.manual_seed(132)
    net = Network().cuda()
    x = torch.randn(320,3,32,32,device="cuda")
    y = torch.randint(10,(320,),device="cuda")
    history = History("joint2")
    history.update(net, x[:125], 0)
    from sets import train_task
    _, _, actions = train_task(net, history, ((x[:256],y[:256]), (x[256:],y[256:])),
                               0, "joint2", 1, True, pairwise=True, correction_fn=Selector("P"))
    assert any(r["reference"] and r["attempts"] for r in actions)
    print("checked",[(r["eligible"],r["feasible"],r["chosen"]) for r in actions],flush=True)


def probes(s, snapshots, data):
    assert set(snapshots) == set(range(1,10))
    net = Network().cuda()
    rows = []
    for t, (state, variants) in snapshots.items():
        net.load_state_dict(state)
        for name, (weights, info) in variants.items():
            net.assign(weights.cuda())
            # Only locked states can use old validation tasks.
            prior = [score(net, j, data[j][1]) for j in range(t)]
            ce, acc = score(net, t, data[t][1])
            rows.append(dict(seed=s, task=t+1, choice=name, **info, current_ce=ce,
                             current_pct=acc, old_ce=mean(x[0] for x in prior),
                             old_pct=mean(x[1] for x in prior)))
    return rows


def run(seed, mode, data, root):
    snapshots = {}
    def capture(model, task, options):
        variants = {m:(z.cpu(),info) for m,(z,info) in options.items()}
        snapshots[task] = cpu_copy(model), variants
    selector = Selector(mode, capture if mode == "R" else None)
    # All three groups use the same filters and history as the two-batch reference.
    result = train_arm(seed, "joint2", data, root, folder=OUT, pairwise=True, correction_fn=selector)
    for group in result.values():
        for row in group:
            row["arm"] = mode
    for stage in result["stages"]:
        ep = [u for u in result["updates"] if u["task"] == stage["after"] and u["chosen"]]
        stage.update(changed=len(ep), kept_changes=sum(u["epoch"]<=stage["selection"] for u in ep))
    summary = result["seeds"][0]
    for key in ("changed","kept_changes"):
        summary[key] = sum(row[key] for row in result["stages"])
    t0 = perf_counter()
    result["probes"] = probes(seed, snapshots, data) if mode=="R" else []
    summary["offline_seconds"] = perf_counter()-t0 if mode=="R" else 0.
    return result


def main():
    configure()
    OUT.mkdir(exist_ok=True, parents=True)
    print("start", guard(OUT), flush=True)
    check()
    tables = {k:[] for k in ("seeds","trajectory","stages","updates","probes")}
    root = os.environ["IMAGE_ROOT"]
    for s in SEEDS:
        data = batches(root,s)
        for i, mode in enumerate(MODES):
            path = OUT / f"{s}-{i}.json"
            if not path.is_file():
                print("begin",s,i,flush=True)
                out = run(s,mode,data,root)
                tmp = path.with_suffix(".part")
                tmp.write_text(json.dumps(out,allow_nan=False))
                tmp.replace(path)
                print("saved",s,i,guard(OUT),torch.cuda.max_memory_allocated(),flush=True)
            else:
                out = json.loads(path.read_text())
            assert (out["seeds"][0]["seed"],out["seeds"][0]["arm"]) == (s,mode)
            for k in tables:
                tables[k].extend(out[k])
        del data
    assert [len(tables[k]) for k in ("seeds","trajectory","stages","probes")] == [9,585,90,81]
    for k,rows in tables.items():
        write_csv(OUT/(k+".csv"),rows)
    print("done",guard(OUT),torch.cuda.max_memory_allocated(),flush=True)


if __name__ == "__main__":
    main()
