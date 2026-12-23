"""Matched-rate CIFAR-100 comparison. See results/30/plan.md."""
import json
import os
from pathlib import Path

import torch

from run import write_csv
from sets import batches, configure, guard, train_arm
from theo_cl.arc import Selector

OUT = Path("outputs/30")
SEEDS = (3, 4, 5)
ARMS = {"S": "sgp05", "R": "joint2", "B": "ridge", "P": "joint2"}
RATE = .05


def run(s, mode, data, root):
    options = {"correction_fn": Selector(mode)} if mode in ("P", "R") else {}
    raw = train_arm(s, ARMS[mode], data, root, folder=OUT, pairwise=True,
                    initial_lr=RATE, **options)
    for rows in raw.values():
        for row in rows:
            row["arm"] = mode
    for stage in raw["stages"]:
        chosen = [r for r in raw["updates"] if r["task"] == stage["after"] and r["chosen"]]
        stage["changed"] = len(chosen)
        stage["kept_changes"] = sum(r["epoch"] <= stage["selection"] for r in chosen)
    for key in ("changed", "kept_changes"):
        raw["seeds"][0][key] = sum(row[key] for row in raw["stages"])
    return raw


def verify(raw, s, mode):
    assert (raw["seeds"][0]["seed"], raw["seeds"][0]["arm"]) == (s, mode)
    assert len(raw["trajectory"]) == 65 and len(raw["stages"]) == 10
    assert all(r["initial_lr"] == RATE for r in raw["stages"])
    assert bool(raw["updates"]) == (mode in ("P", "R"))
    assert bool(raw["stages"][0]["ranks"]) == (mode == "S")
    assert all(not r["rotated"] and r["chosen"] == (r["p_k"] if mode == "P" else 0)
               for r in raw["updates"])
    first = next(r for r in raw["trajectory"] if r["after"] == r["task"] == 1)
    return first["loss"], first["accuracy_pct"], raw["stages"][0]["validation_loss"]


def main():
    configure()
    OUT.mkdir(exist_ok=True, parents=True)
    print("start", guard(OUT), flush=True)
    from routes import check
    check()
    root = os.environ["IMAGE_ROOT"]
    tables = {k: [] for k in ("seeds", "stages", "trajectory", "updates")}
    for s in SEEDS:
        data = batches(root, s)
        first = None
        for i, mode in enumerate(ARMS):
            path = OUT / f"{s}-{i}.json"
            if path.is_file():
                raw = json.loads(path.read_text())
            else:
                print("begin", s, i, RATE, flush=True)
                raw = run(s, mode, data, root)
            key = verify(raw, s, mode)
            if first is None:
                first = key
            if key != first:
                raise ValueError("inconsistent first task")
            if not path.exists():
                tmp = path.with_suffix(".part")
                tmp.write_text(json.dumps(raw, allow_nan=False))
                tmp.replace(path)
                print("saved", s, i, guard(OUT), torch.cuda.max_memory_allocated(), flush=True)
            for k, rows in raw.items():
                tables[k].extend(rows)
        del data
    assert [len(tables[k]) for k in ("seeds", "stages", "trajectory")] == [12, 120, 780]
    for key, rows in tables.items():
        tmp = OUT / (key + ".tmp")
        write_csv(tmp, rows)
        tmp.replace(OUT / (key + ".csv"))
    print("done", guard(OUT), torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
