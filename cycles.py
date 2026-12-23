"""Independent seeds and a matched latest-center control. See results/32/plan.md."""
import json
import os
from pathlib import Path

import torch

from run import write_csv
from sets import batches, configure, guard, train_arm
from theo_cl.grouped import apply, factors, merge
from theo_cl.vision import History
from units import SIZE, run as fixed_run, smoke

OUT = Path("outputs/32")
SEEDS = (6, 7, 8, 9, 10)
MODES = ("T", "S", "R", "L", "A", "G")
BASE = {"R": "joint2", "S": "sgp05", "G": "gpm"}


def execution(seed):
    main = MODES[:-1]
    offset = SEEDS.index(seed)
    return main[offset:] + main[:offset] + ("G",)


def check_latest():
    # L must erase a nonzero inherited gradient, without changing the factors.
    gen = torch.Generator().manual_seed(324)
    def array(n, m):
        return torch.randn(n, m, dtype=torch.float64, generator=gen)
    def psd(n):
        x = array(n, n)
        return x @ x.T
    w, v = array(4, 3), array(4, 3)
    prev, _ = merge(None, psd(4), psd(3), w, "L")
    r, s = psd(4), psd(3)
    latest, stats = merge(prev, r, s, v, "L")
    carried, _ = merge(prev, r, s, v, "T")
    assert stats[0] > 0
    for a,b in zip(latest[:2], carried[:2]):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(apply(factors(latest), v), latest[2])
    torch.testing.assert_close(apply(factors(latest), w)-latest[2],
                               apply(factors(latest), w-v))
    torch.testing.assert_close(latest[2]-carried[2], apply(factors(prev), v)-prev[2])


def history_bytes(h):
    arrays = h.maps + [x for x in h.moments if x is not None]
    for ref, blocks in h.records:
        arrays.append(ref)
        arrays.extend(v for block in blocks for v in block)
    return (sum(x.element_size()*x.numel() for x in arrays)
            + sum(x.nbytes for state in h.spaces for x in state if x is not None))


def run(s, mode, data, root):
    if mode not in BASE:
        return fixed_run(s, mode, data, root, folder=OUT)
    torch.cuda.reset_peak_memory_stats()
    h = History(BASE[mode])
    raw = train_arm(s, BASE[mode], data, root, folder=OUT, pairwise=True,
                    initial_lr=.01 if mode == "G" else .05, history=h)
    for rows in raw.values():
        for r in rows:
            r["arm"] = mode
    raw["seeds"][0].update(history_bytes=history_bytes(h), peak_bytes=torch.cuda.max_memory_allocated())
    raw["history"] = []
    return raw


def verify(raw, s, mode):
    assert len(raw["trajectory"]) == 65 and len(raw["stages"]) == 10
    assert len(raw["seeds"]) == 1
    assert all((row["seed"],row["arm"]) == (s, mode) for rows in raw.values() for row in rows)
    assert all(r["initial_lr"] == (.01 if mode == "G" else .05) for r in raw["stages"])
    assert bool(raw["updates"]) == (mode not in ("S", "G"))
    assert all(not r["rotated"] for r in raw["updates"])
    assert len(raw["history"]) == (0 if mode in BASE else 9)
    assert all(r["history_bytes"] == SIZE for r in raw["history"])
    if mode == "L":
        assert all(r["jump"] == r["inherited"] for r in raw["history"])
    assert raw["seeds"][0]["history_bytes"] > 0


def main():
    configure()
    OUT.mkdir(exist_ok=True, parents=True)
    print("start", guard(OUT), flush=True)
    check_latest()
    smoke()
    root = os.environ["IMAGE_ROOT"]
    tables = {k: [] for k in ("seeds", "stages", "trajectory", "updates", "history")}
    for s in SEEDS:
        data = batches(root, s)
        for mode in execution(s):
            i = MODES.index(mode)
            path = OUT / f"{s}-{i}.json"
            if path.is_file():
                raw = json.loads(path.read_text())
            else:
                print("begin", s, i, flush=True)
                raw = run(s, mode, data, root)
            verify(raw, s, mode)
            if not path.exists():
                tmp = path.with_suffix(".part")
                tmp.write_text(json.dumps(raw, allow_nan=False))
                tmp.replace(path)
                print("saved", s, i, guard(OUT), torch.cuda.max_memory_allocated(), flush=True)
            for k in tables:
                tables[k].extend(raw[k])
        del data
    assert [len(tables[k]) for k in ("seeds","stages","trajectory","history")] == [30,300,1950,135]
    for name, rows in tables.items():
        tmp = OUT / (name + ".tmp")
        write_csv(tmp, rows)
        tmp.replace(OUT/(name+".csv"))
    print("done", guard(OUT), flush=True)


if __name__ == "__main__":
    main()
