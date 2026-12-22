"""Experiments 09–10. One matched-sample study with a paired intervention."""
import csv
import json
import os
from pathlib import Path
from time import perf_counter

from engine import OUT, SEEDS, fit, storage_guard, views
from run import paired, write_csv, write_json
from train import assess, get_data, initialize, inputs, permutations
from theo_cl.factors import Matched, STEP_METHODS, MEASURED
from theo_cl.intervention import Instrument, FIELDS, permute_within_windows
from theo_cl.drift import Filter
import numpy as np
import torch
from torch.nn.functional import one_hot

DEST = Path("outputs/09")
METHODS = ("multi", "path", "scaled", "ridge", "truncated", "all_hard", "cut", "shuffle")
METRICS = ("final_pct", "old_pct", "new_pct", "acquired_pct", "gain_pp", "forgetting_pp",
           "bwt_pp", "old_loss_delta", "over_steps", "early_pct", "late_pct", "first5_drop_pp")


def record(seed, method):
    return DEST/f"{seed}-{METHODS.index(method)}.json"


def train(X, y, perms, seed, method):
    snapshots = [initialize(seed)]
    w = torch.as_tensor(np.concatenate([v.ravel() for v in snapshots[0]]), device="cuda")
    labels = one_hot(torch.as_tensor(y, device=w.device, dtype=torch.long), 10).float()
    history = Matched(method, views(w))
    stages, stats, masks = [], [], []
    mask_file = DEST/f"{seed}.npz"
    if method == "shuffle":
        with np.load(mask_file, allow_pickle=False) as file:
            original = file["masks"]
        if original.shape != (9, 27000):
            raise ValueError("missing intervention mask")
    for t, p in enumerate(perms):
        start = perf_counter()
        current = torch.as_tensor(inputs(X, p), device=w.device)
        rng = np.random.default_rng([seed, t, 501])
        order = np.stack([rng.permutation(len(y)) for _ in range(5)]).reshape(-1, 5, 10)
        order = torch.as_tensor(order, device=w.device)
        before = history.c
        project = None
        if t and method in MEASURED:
            schedule = permute_within_windows(original[t-1], seed, t) if method=="shuffle" else None
            project = Instrument(history, views(w), order.numel()//10, schedule)
        elif t and method not in STEP_METHODS:
            project = Filter(history, views(w))
        fit(current, labels, w, order, None, project, filters=history.maps)
        snapshot = [W.cpu().numpy().copy() for W in views(w)]
        if t == 0:
            with np.load(OUT/f"{seed}.npz", allow_pickle=False) as ref:
                for j, W in enumerate(snapshot):
                    np.testing.assert_allclose(W, ref[f"arr_{j}"], rtol=0, atol=1e-7)
        snapshots.append(snapshot)
        more = t+1 < len(perms)
        samples = None
        if more:
            idx = torch.as_tensor(rng.choice(len(y), 300, replace=False), device=w.device)
            samples = current if method=="all_hard" else current.index_select(0, idx)
        cost = history.append(views(w), samples)
        if t and method in MEASURED:
            diagnostics = project.summarize(cost-before)
            stats.append(dict(after=t+1, **diagnostics))
            if method == "cut":
                masks.append(project.mask.cpu().numpy().copy())
            if method == "shuffle" and diagnostics["removed"] != original[t-1].sum():
                raise ArithmeticError("intervention counts differ")
        ranks = [q.shape[1] for q in history.basis] if more and method!="ridge" else [None]*3
        hard = [int(np.sum(a == 1)) for a in history.importance] if more and method=="scaled" else [None]*3
        row = dict(after=t+1, reference=.05*t, cost=cost, hidden1=ranks[0], hidden2=ranks[1],
                   readout=ranks[2], hard1=hard[0], hard2=hard[1], hard3=hard[2],
                   seconds=perf_counter()-start)
        stages.append(row)
        print("stage", t+1, "seconds", round(row["seconds"], 2), "cost", cost,
              "counts", [int(stats[-1][k]) for k in ("raw_down", "beneficial", "removed")]
              if t and method in MEASURED else [], "bytes", storage_guard(), flush=True)
    if method == "cut":
        np.savez(mask_file, masks=np.stack(masks))
    return snapshots, stages, stats, history.coefficients


def extra(stages, trace):
    acc = [float(s["acquired_pct"]) for s in stages]
    def old(t):
        group = [float(r["accuracy_pct"]) for r in trace
                 if int(r["task"]) <= 5 and int(r["after"]) == t]
        if len(group) != 5:
            raise ValueError("incomplete fixed cohort")
        return float(np.mean(group))
    return dict(early_pct=float(np.mean(acc[:5])), late_pct=float(np.mean(acc[5:])),
                first5_drop_pp=old(5)-old(10))


def archive():
    groups = {}
    for exp, method in (("06", "gpm"), ("08", "drift")):
        def load(file):
            with (Path("outputs")/exp/(file+".csv")).open() as f:
                return [r for r in csv.DictReader(f) if r["method"] == method]
        rows, stages, trace = map(load, ("seeds", "stages", "trajectory"))
        for s in SEEDS:
            def seeded(records):
                return [r for r in records if int(r["seed"]) == s]
            row, = seeded(rows)
            row.update(extra(seeded(stages), seeded(trace)))
            groups[method, s] = row
    return groups


def aggregate():
    groups = archive()
    rows, stages, traces, counters = [], [], [], []
    for method in METHODS:
        for seed in SEEDS:
            blob = json.loads(record(seed, method).read_text())
            if (blob["seed"], blob["method"]) != (seed, method):
                raise ValueError("mispaired values")
            row = dict(seed=seed, method=method, **blob["metrics"], seconds=blob["seconds"],
                       **{f"penalty_{i+1}":v for i,v in enumerate(blob["coefficients"])})
            groups[method, seed] = row
            rows.append(row)
            for dest, key in ((stages, "stages"), (traces, "trajectory"), (counters, "diagnostics")):
                dest.extend(dict(seed=seed, method=method, **d) for d in blob[key])
    if [len(x) for x in (rows, stages, traces, counters)] != [24,240,1320,81]:
        raise ValueError("incomplete study")
    for seed in SEEDS:
        mask_counts = {}
        for m in ("cut","shuffle"):
            mask_counts[m] = [r["removed"] for r in counters if r["method"]==m and r["seed"]==seed]
        if mask_counts["cut"] != mask_counts["shuffle"]:
            raise ValueError("unpaired intervention counts")
    by = {m: {k:[float(groups[m, s][k]) for s in SEEDS] for k in METRICS}
          for m in (*METHODS, "gpm", "drift")}
    means = {m: {k:float(np.mean(x)) for k,x in z.items()} for m,z in by.items()}
    contrasts = [("multi",m) for m in ("gpm","path","scaled","ridge","truncated","drift")]
    contrasts += [("all_hard","gpm"), ("drift","all_hard"), ("cut","shuffle"), ("cut","multi")]
    effects = {f"{a}_minus_{b}":{k:paired(by[a][k],by[b][k]) for k in METRICS}
               for a,b in contrasts}
    for stem, table in (("seeds",rows), ("stages",stages), ("trajectory",traces),
                         ("diagnostics",counters)):
        temp = DEST/(stem+".part")
        temp.unlink(missing_ok=True)
        write_csv(temp, table)
        temp.replace(DEST/(stem+".csv"))
    write_json(DEST/"summary.json", dict(n=len(SEEDS), means=means, effects=effects))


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
    archive()
    data = get_data()
    for i, method in enumerate(METHODS):
        for seed in SEEDS:
            path = record(seed, method)
            if path.exists():
                print("retained", path.name)
                continue
            print("running", seed, i, flush=True)
            start = perf_counter()
            perms = permutations(seed)
            snapshots, stages, diagnostics, coefficients = train(*data[:2], perms, seed, method)
            elapsed = perf_counter()-start
            metrics, trace = assess(data, perms, snapshots, stages)
            metrics["over_steps"] = int(metrics["over_steps"])
            metrics.update(extra(stages, trace))
            if method == "path":
                matched = json.loads(record(seed,"multi").read_text())
                for left, right in zip(stages[:2], matched["stages"][:2]):
                    for k in ("cost", "acquired_pct", "old_sum"):
                        np.testing.assert_allclose(left[k], right[k], atol=1e-6, rtol=0)
            temp = path.with_suffix(".part")
            write_json(temp, dict(seed=seed, method=method, metrics=metrics, seconds=elapsed,
                                  stages=stages, trajectory=trace, diagnostics=diagnostics,
                                  coefficients=coefficients))
            temp.replace(path)
            print("result", seed, i, metrics, "elapsed", elapsed,
                  "peak", torch.cuda.max_memory_allocated(), flush=True)
    aggregate()
    print("done", storage_guard())


if __name__ == "__main__":
    main()
