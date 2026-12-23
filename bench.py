"""Matched controls for the shared-head benchmark. No official test data."""
import gzip
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from axes import anchor
from blocks import evaluate
from engine import fit, storage_guard, views
from panels import groups
from run import write_csv
from theo_cl.data import CACHE
from theo_cl.factors import Matched, THRESHOLDS
from theo_cl.matrix import extend_basis
from train import initialize, inputs, permutations

DEST = Path("outputs/25")
ARMS = ("sgd", "gpm", "scaled", "ridge")


@torch.no_grad()
def run_seed(s, X, y):
    start = perf_counter()
    first = anchor(s, X[6000:], y[6000:])
    shared = perf_counter() - start
    target = one_hot(torch.as_tensor(y[6000:], device="cuda", dtype=torch.long), 10).float()
    models, stages = {}, []
    for a, arm in enumerate(ARMS):
        w = torch.as_tensor(first, device="cuda").clone()
        history = Matched(arm, views(w)) if arm in ("scaled", "ridge") else None
        basis = [np.empty((v.shape[1], 0)) for v in views(w)] if arm == "gpm" else None
        path = [np.concatenate([v.ravel() for v in initialize(s)])]
        for t, perm in enumerate(permutations(s)):
            start = perf_counter()
            current = torch.as_tensor(inputs(X[6000:], perm), device="cuda")
            order, ids = groups(s, t, len(target))
            if t:
                fit(current, target, w, torch.as_tensor(order, device=w.device),
                    basis, None, filters=None if history is None else history.maps)
            path.append(w.cpu().numpy().copy())
            if t < 9 and arm != "sgd":
                h = current.index_select(0, torch.as_tensor(ids[0], device=w.device))
                if history:
                    history.append(views(w), h)
                else:
                    for j, W in enumerate(views(w)):
                        basis[j] = extend_basis(basis[j], h.double().cpu().numpy(), THRESHOLDS[j])
                        h = torch.relu(h @ W.T)
                del h
            torch.cuda.synchronize()
            stages.append(dict(seed=s, arm=arm, after=t+1, seconds=perf_counter()-start,
                               shared_first_seconds=shared if t == 0 else 0.))
            print("stage", s, a, t+1, round(stages[-1]["seconds"], 2), storage_guard(), flush=True)
            del current
        models[arm] = np.stack(path)
        if not np.array_equal(path[1], first):
            raise ArithmeticError("anchor")
    print("locked", s, flush=True)
    rows, scores = evaluate(s, models, X[:6000], y[:6000])
    for r in scores:
        r["seconds"] = sum(v["seconds"] for v in stages if v["arm"] == r["arm"])
    tmp = DEST/f"{s}.part"
    with gzip.open(tmp, "wt") as f:
        json.dump(dict(stages=stages, trajectory=rows, seeds=scores), f, allow_nan=False)
    tmp.replace(DEST/f"{s}.json.gz")


def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("device count")
    desired = os.environ["CUDA_VISIBLE_DEVICES"]
    if desired.startswith("GPU-") and str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") != desired[4:]:
        raise RuntimeError("device mismatch")
    torch.set_float32_matmul_precision("highest")
    DEST.mkdir(parents=True, exist_ok=True)
    print("start", storage_guard(), flush=True)
    with np.load(CACHE, allow_pickle=False) as f:
        X = (f["x_train"].reshape(60000, 784).astype(np.float32)/255.-.1307)/.3081
        y = f["y_train"]
    data = []
    for s in range(3, 8):
        path = DEST/f"{s}.json.gz"
        if not path.exists():
            run_seed(s, X, y)
        with gzip.open(path, "rt") as f:
            data.append(json.load(f))
    for k, n in (("seeds", 20), ("trajectory", 1100), ("stages", 200)):
        rows = [r for d in data for r in d[k]]
        if len(rows) != n:
            raise ValueError("row count")
        write_csv(DEST/(k+".csv"), rows)
    print("done", storage_guard(), torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
