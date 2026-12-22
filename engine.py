"""Experiment 06. Paired all-layer MLP runs on one CUDA device."""
import json
import os
from pathlib import Path
from time import perf_counter

from run import paired, write_csv, write_json
from train import assess, get_data, initialize, inputs, permutations
import numpy as np
import torch
from torch.nn.functional import one_hot

from theo_cl.matrix import extend_basis
from theo_cl.sketch import Projection, Region, statistics

OUT = Path("outputs/06")
METHODS = ("gpm", "choose", "top")
SEEDS = (0, 1, 2)


def storage_guard():
    used = sum(p.stat().st_blocks*512 for p in Path(".").rglob("*")
               if p.is_file() and not p.is_symlink() and not
               set(p.parts).intersection({".git", ".venv", "reference"}))
    if used >= 1_500_000_000:
        raise RuntimeError("storage guard")
    return used


def views(w):
    return [x.view(shape) for x, shape in zip(w.split((78400, 10000, 1000)),
                                             ((100, 784), (100, 100), (10, 100)))]


def fit(X, y, w, order, basis, project, *, filters=None):
    """Capture repeated minibatches without changing the SGD or shuffle schedule."""
    A, B, C = views(w)
    if basis and filters is not None:
        raise ValueError("use either bases or explicit input filters")
    if basis or filters is not None:
        if basis:
            filters = [np.eye(len(q))-q @ q.T for q in basis]
        first, second, last = [X.new_tensor(v) for v in filters]
        projected = X @ first
    else:
        projected = second = last = None
    buf = order[0].clone()

    def step(idx):
        x = X.index_select(0, idx)
        a = torch.relu(x @ A.T)
        h = torch.relu(a @ B.T)
        d3 = (torch.softmax(h @ C.T, dim=1) - y.index_select(0, idx)) * .001
        d2 = (d3 @ C) * (h > 0)
        d1 = (d2 @ B) * (a > 0)
        C.sub_(d3.T @ (h if last is None else h @ last))
        B.sub_(d2.T @ (a if second is None else a @ second))
        A.sub_(d1.T @ (x if projected is None else projected.index_select(0, idx)))
        if project is not None:
            project(w)

    saved = w.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            step(buf[0])
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for idx in buf.unbind():
            step(idx)
    w.copy_(saved)
    if hasattr(project, "shorten"):
        project.shorten.zero_()
    if hasattr(project, "reset"):
        project.reset(w)
    for group in order.unbind():
        buf.copy_(group)
        graph.replay()
    torch.cuda.synchronize()
    if not torch.isfinite(w).all():
        raise ArithmeticError("nonfinite model")


def train(X, y, perms, seed, method, first):
    snapshots = [initialize(seed)]
    w = torch.as_tensor(np.concatenate([v.ravel() for v in snapshots[0]]), device="cuda")
    labels = one_hot(torch.as_tensor(y, device=w.device, dtype=torch.long), 10).float()
    region = None if method == "gpm" else Region((78400, 11000), w.device, method == "choose")
    basis = [np.empty((W.shape[1], 0)) for W in snapshots[0]]
    stages = []
    for t, p in enumerate(perms):
        start = perf_counter()
        current = torch.as_tensor(inputs(X, p), device=w.device)
        rng = np.random.default_rng([seed, t, 501])
        order = np.stack([rng.permutation(len(y)) for _ in range(5)]).reshape(-1, 5, 10)
        order = torch.as_tensor(order, device=w.device)
        fit(current, labels, w, order, basis if t and region is None else None,
            Projection(region) if t and region is not None else None)
        snapshot = [W.cpu().numpy().copy() for W in views(w)]
        if t == 0:
            if first is None:
                first = snapshot
            for ref, new in zip(first, snapshot):
                np.testing.assert_allclose(new, ref, atol=1e-7, rtol=0)
        snapshots.append(snapshot)
        row = dict(after=t+1, reference=t*.05, proxy=None, rho_top=None, rho_repair=None,
                   selected=None, center_error=None, trace_fraction=None, width=None,
                   tau_1=None, tau_2=None, hidden1=None, hidden2=None, readout=None)
        more = t+1 < len(perms)
        if region is not None:
            stats = statistics(current, labels, views(w), seed, t) if more else None
            row.update(region.finish(w, stats))
            row["proxy"] = region.c
        elif more:
            idx = torch.as_tensor(rng.choice(len(y), 300, replace=False), device=w.device)
            x = current.index_select(0, idx)
            A, B, _ = views(w)
            h1 = torch.relu(x @ A.T)
            h2 = torch.relu(h1 @ B.T)
            for j, h in enumerate((x, h1, h2)):
                basis[j] = extend_basis(basis[j], h.double().cpu().numpy(), (.95, .99, .99)[j])
            row["hidden1"], row["hidden2"], row["readout"] = [q.shape[1] for q in basis]
        row["seconds"] = perf_counter()-start
        stages.append(row)
        print("stage", t+1, "s", round(row["seconds"], 2), "proxy", row["proxy"],
              "choice", row["selected"], "fraction", row["trace_fraction"],
              "bytes", storage_guard(), flush=True)
    return snapshots, stages, first


def aggregate(folder):
    rows, stages, records = [], [], []
    for seed in SEEDS:
        for number, method in enumerate(METHODS):
            data = json.loads((folder/f"{seed}-{number}.json").read_text())
            if data["seed"] != seed or data["method"] != method:
                raise ValueError("mispaired records")
            metrics = data["metrics"]
            rows.append(dict(seed=seed, method=method, **metrics, seconds=data["seconds"]))
            stages.extend(dict(seed=seed, method=method, **d) for d in data["stages"])
            records.extend(dict(seed=seed, method=method, **d) for d in data["trajectory"])
    if (len(stages), len(records)) != (90, 495):
        raise ValueError("incomplete trajectories")
    groups = {m: {k: [r[k] for r in rows if r["method"] == m] for k in metrics}
              for m in METHODS}
    means = {m: {k: float(np.mean(v)) for k, v in g.items()} for m, g in groups.items()}
    comparisons = {f"choose_minus_{m}": {k: paired(groups["choose"][k], groups[m][k])
                                       for k in metrics} for m in ("gpm", "top")}
    for name, table in (("seeds", rows), ("stages", stages), ("trajectory", records)):
        write_csv(folder/(name+".csv"), table)
    write_json(folder/"summary.json", dict(n=len(SEEDS), means=means, **comparisons))


@torch.no_grad()
def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select a single visible CUDA device")
    dev = torch.cuda.get_device_properties(0)
    check = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if check.startswith("GPU-") and str(dev.uuid).removeprefix("GPU-") != check[4:]:
        raise RuntimeError("device mismatch")
    torch.set_float32_matmul_precision("highest")
    OUT.mkdir(exist_ok=True, parents=True)
    print("device", dev.name, torch.__version__, "bytes", storage_guard())
    data = get_data()
    for seed in SEEDS:
        perms = permutations(seed)
        first = None
        for i, method in enumerate(METHODS):
            path = OUT/f"{seed}-{i}.json"
            if path.exists():
                print("retained", path.name)
                if i == 0:
                    with np.load(OUT/f"{seed}.npz", allow_pickle=False) as f:
                        first = [f[f"arr_{j}"] for j in range(3)]
                continue
            print("running", seed, i, flush=True)
            start = perf_counter()
            snapshots, diag, first = train(*data[:2], perms, seed, method, first)
            elapsed = perf_counter()-start
            if i == 0:
                np.savez(OUT/f"{seed}.npz", *first)
            metrics, trace = assess(data, perms, snapshots, diag)
            metrics["over_steps"] = int(metrics["over_steps"])
            print("result", seed, i, metrics, "elapsed", elapsed,
                  "peak", torch.cuda.max_memory_allocated(), flush=True)
            temp = path.with_suffix(".part")
            write_json(temp, dict(seed=seed, method=method, metrics=metrics, seconds=elapsed,
                                  stages=diag, trajectory=trace))
            temp.replace(path)
    aggregate(OUT)
    print("done", storage_guard())


if __name__ == "__main__":
    main()
