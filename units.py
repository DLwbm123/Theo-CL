"""Fixed-history split CIFAR-100 runs. See results/31/plan.md."""
import json
import os
from pathlib import Path

import torch

from run import write_csv
from sets import Network, batches, configure, guard, train_arm, train_task
from theo_cl.grouped import FixedHistory, apply, factors, merge
from theo_cl.step import correct

OUT = Path("outputs/31")
SEEDS = (3, 4, 5)
MODES = ("T", "A")
SIZE = 124_711_520


def reference(model, history, t, samples, rotate, *, pairwise):
    if rotate or not pairwise:
        raise ValueError("use the two-batch reference only")
    with history.expanded():
        return correct(model, history, t, samples, False, pairwise=True)


def algebra():
    # Compare the matrix-free map with the explicit operator on a small layer.
    def diag(x):
        return torch.diag(torch.tensor(x, dtype=torch.float64))
    r1, r2 = diag([3,1]), diag([1,2])
    s1, s2 = diag([1,3,1]), diag([3,1,2])
    w = torch.arange(6, dtype=torch.float64).reshape(2,3) + 1
    first, _ = merge(None, r1, s1, w, "T")
    torch.testing.assert_close(apply(factors(first), w), r1 @ w @ s1)
    ref = w.T.contiguous().reshape(2,3)
    old = r1 @ (ref-w) @ s1
    exact = torch.kron(r1, s1) + torch.kron(r2, s2)
    for mode in MODES:
        block, stats = merge(first, r2, s2, ref, mode)
        L, M = factors(block)
        approx = torch.kron(L, M)
        diff = (approx-exact).view(2,3,2,3)
        for axis in ("abcb->ac", "abad->bd"):
            residual = torch.einsum(axis, diff)
            torch.testing.assert_close(residual, torch.zeros_like(residual))
        g = apply((L,M), ref)-block[2]
        if mode == "T":
            torch.testing.assert_close(g, old)
            prediction = old + apply((L,M), w-ref)
            torch.testing.assert_close(apply((L,M), w)-block[2], prediction)
        else:
            torch.testing.assert_close(block[2], r1 @ w @ s1 + r2 @ ref @ s2)
            assert (g-old).norm() > 0
        assert stats[2] < 1e-20 and stats[3] > 0


def smoke():
    algebra()
    torch.manual_seed(131)
    net = Network().cuda()
    x = torch.randn(320,3,32,32,device="cuda")
    y = torch.randint(10,(320,),device="cuda")
    rows = []
    h = FixedHistory("T", rows.append)
    h.update(net,x[:125],0)
    _, _, actions = train_task(net,h,((x[:256],y[:256]), (x[256:],y[256:])),
                               3,"joint2",1,True,pairwise=True,correction_fn=reference,
                               initial_lr=.05)
    h.update(net,x[125:250],1)
    assert any(r["reference"] for r in actions)
    assert not h.records and h.active is None and all(x["history_bytes"] == SIZE for x in rows)
    assert rows[-1]["jump_a"] > rows[-1]["jump_t"]
    print("checked", len(rows), h.size(), rows[-1]["jump_t"], rows[-1]["jump_a"], flush=True)


def run(s, mode, data, root, *, folder=OUT):
    torch.cuda.reset_peak_memory_stats()
    history = []
    def collect(row):
        if row["history_bytes"] != SIZE:
            raise ArithmeticError("unexpected history size")
        history.append(dict(seed=s, arm=mode, **row))
    h = FixedHistory(mode, collect)
    raw = train_arm(s,"joint2",data,root,folder=folder,pairwise=True,initial_lr=.05,
                    correction_fn=reference,history=h)
    assert not h.records and h.active is None and h.count == 9
    for group in raw.values():
        for row in group:
            row["arm"] = mode
    raw["seeds"][0].update(history_bytes=h.size(), peak_bytes=torch.cuda.max_memory_allocated())
    raw["history"] = history
    return raw


def main():
    configure()
    OUT.mkdir(exist_ok=True, parents=True)
    print("start", guard(OUT), flush=True)
    smoke()
    root = os.environ["IMAGE_ROOT"]
    tables = {k:[] for k in ("seeds","stages","trajectory","updates","history")}
    for s in SEEDS:
        data = batches(root, s)
        for i, mode in enumerate(MODES):
            path = OUT / f"{s}-{i}.json"
            if path.is_file():
                raw = json.loads(path.read_text())
            else:
                print("begin",s,i,flush=True)
                raw = run(s,mode,data,root)
                tmp = path.with_suffix(".part")
                tmp.write_text(json.dumps(raw, allow_nan=False))
                tmp.replace(path)
                print("saved",s,i,guard(OUT),torch.cuda.max_memory_allocated(),flush=True)
            assert (raw["seeds"][0]["seed"],raw["seeds"][0]["arm"]) == (s,mode)
            assert all(x["initial_lr"] == .05 for x in raw["stages"])
            assert len(raw["history"]) == 9 and len(raw["trajectory"]) == 65
            for name, rows in raw.items():
                tables[name].extend(rows)
        del data
    assert [len(tables[k]) for k in ("seeds","stages","trajectory","history")] == [6,60,390,54]
    for name,rows in tables.items():
        tmp = OUT / (name + ".tmp")
        write_csv(tmp, rows)
        tmp.replace(OUT/(name+".csv"))
    print("done",guard(OUT),flush=True)


if __name__ == "__main__":
    main()
