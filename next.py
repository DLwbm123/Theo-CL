"""Experiment 08. Cumulative layer constraint with and without the original region."""
from pathlib import Path
from time import perf_counter
import csv
import json
import os

from engine import OUT, SEEDS, fit, storage_guard, views
from run import paired, write_csv, write_json
from train import assess, get_data, initialize, inputs, permutations
from theo_cl.drift import Drift, Filter
from theo_cl.sketch import Region, Projection, statistics
import numpy as np
import torch
from torch.nn.functional import one_hot

DEST = Path("outputs/08")
METHODS = ("joint", "drift")


def train(X, y, perms, seed, method):
    snapshots = [initialize(seed)]
    w = torch.as_tensor(np.concatenate([v.ravel() for v in snapshots[0]]), device="cuda")
    labels = one_hot(torch.as_tensor(y, device=w.device, dtype=torch.long), 10).float()
    history = Region((78400, 11000), w.device, True) if method == "joint" else None
    guard = Drift()
    stages = []
    for t, p in enumerate(perms):
        start = perf_counter()
        current = torch.as_tensor(inputs(X, p), device=w.device)
        rng = np.random.default_rng([seed, t, 501])
        order = np.stack([rng.permutation(len(y)) for _ in range(5)]).reshape(-1, 5, 10)
        order = torch.as_tensor(order, device=w.device)
        joint = Projection(history) if t and history is not None else None
        filt = Filter(guard, views(w), joint) if t else None
        fit(current, labels, w, order, None, filt)
        snapshot = [W.cpu().numpy().copy() for W in views(w)]
        if not t:
            with np.load(OUT/f"{seed}.npz", allow_pickle=False) as first:
                for j, weights in enumerate(snapshot):
                    np.testing.assert_allclose(weights, first[f"arr_{j}"], rtol=0, atol=1e-7)
        snapshots.append(snapshot)
        more = t+1 < len(perms)
        cost = guard.finish(views(w), current if more else None)
        row = dict(after=t+1, reference=t*.05, drift=cost, proxy=None,
                   shortened=int(filt.shorten) if filt else 0, rho_top=None, rho_repair=None,
                   selected=None, center_error=None, trace_fraction=None, width=None,
                   tau_1=None, tau_2=None)
        if history is not None:
            stats = statistics(current, labels, views(w), seed, t) if more else None
            row.update(history.finish(w, stats))
            row["proxy"] = history.c
        row["seconds"] = perf_counter()-start
        stages.append(row)
        print("stage", t+1, "s", round(row["seconds"], 2), "costs", cost, row["proxy"],
              "shortened", row["shortened"], "bytes", storage_guard(), flush=True)
    return snapshots, stages


def aggregate():
    with (OUT/"seeds.csv").open() as f:
        ref = {(r["method"], int(r["seed"])): r for r in csv.DictReader(f)}
    rows, stages, trace = [], [], []
    for seed in SEEDS:
        for i, method in enumerate(METHODS):
            data = json.loads((DEST/f"{seed}-{i}.json").read_text())
            if data["seed"] != seed or data["method"] != method:
                raise ValueError("mispaired records")
            metrics = data["metrics"]
            row = dict(seed=seed, method=method, **metrics, seconds=data["seconds"])
            ref[method, seed] = row
            rows.append(row)
            stages.extend(dict(seed=seed, method=method, **d) for d in data["stages"])
            trace.extend(dict(seed=seed, method=method, **d) for d in data["trajectory"])
    if (len(stages), len(trace)) != (60, 330):
        raise ValueError("incomplete trajectories")
    groups = {m: {k: [float(ref[m, s][k]) for s in SEEDS] for k in metrics}
              for m in (*METHODS, "choose", "gpm")}
    means = {m: {k: float(np.mean(v)) for k, v in g.items()} for m, g in groups.items()}
    comparisons = {f"joint_minus_{m}": {k: paired(groups["joint"][k], groups[m][k])
                                       for k in metrics} for m in ("choose", "drift", "gpm")}
    for name, table in (("seeds", rows), ("stages", stages), ("trajectory", trace)):
        write_csv(DEST/(name+".csv"), table)
    write_json(DEST/"summary.json", dict(n=len(SEEDS), means=means, **comparisons))


@torch.no_grad()
def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select one CUDA device")
    card = torch.cuda.get_device_properties(0)
    check = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if check.startswith("GPU-") and str(card.uuid).removeprefix("GPU-") != check[4:]:
        raise RuntimeError("unexpected device")
    torch.set_float32_matmul_precision("highest")
    DEST.mkdir(exist_ok=True, parents=True)
    print("device", card.name, torch.__version__, "bytes", storage_guard())
    data = get_data()
    for seed in SEEDS:
        perms = permutations(seed)
        for i, method in enumerate(METHODS):
            path = DEST/f"{seed}-{i}.json"
            if path.exists():
                print("retained", path.name)
                continue
            print("running", seed, i, flush=True)
            start = perf_counter()
            snapshots, diag = train(*data[:2], perms, seed, method)
            elapsed = perf_counter()-start
            metrics, trace = assess(data, perms, snapshots, diag)
            metrics["over_steps"] = int(metrics["over_steps"])
            print("result", seed, i, metrics, "elapsed", elapsed,
                  "peak", torch.cuda.max_memory_allocated(), flush=True)
            temp = path.with_suffix(".part")
            write_json(temp, dict(seed=seed, method=method, metrics=metrics, seconds=elapsed,
                                  stages=diag, trajectory=trace))
            temp.replace(path)
    aggregate()
    print("done", storage_guard())


if __name__ == "__main__":
    main()
