"""Attribute loss changes to regular updates and corrections. See results/13/plan.md."""
from copy import copy
import csv
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from blocks import BLOCKS, Schedule, correct
from engine import OUT, SEEDS, fit, storage_guard, views
from run import write_csv, write_json
from sample import Memory, gradient, predict
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import inputs, permutations

DEST = Path("outputs/13")
ARMS = ("sample", "center", "full")
N = 2*BLOCKS+1


def batches(seed, t, size):
    rng = np.random.default_rng([seed, t, 501])
    order = np.stack([rng.permutation(size) for _ in range(5)]).reshape(-1, 5, 10)
    return order, rng


def prepare(first, old, labels, idx):
    """Complete all historical measurements before the second task starts."""
    batch = old.index_select(0, idx)
    m = Memory(first.double(), batch.double(), labels[idx].double())
    filters = Matched("ridge", views(first))
    filters.append(views(first), batch)
    torch.cuda.synchronize()
    start = perf_counter()
    g = torch.zeros_like(m.anchor)
    for x, y in zip(old.split(1000), labels.split(1000)):
        g.add_(gradient(m.anchor, x.double(), y.double()), alpha=len(x)/len(old))
    torch.cuda.synchronize()
    extra_seconds = perf_counter()-start
    if not torch.isfinite(g).all():
        raise ArithmeticError("invalid gradient")
    memories = {"sample": m}
    for arm, new in (("center", torch.zeros_like(g)), ("full", g)):
        variant = copy(m)
        variant.blocks = [(S, energy, R, v) for (S, energy, R, _), v in zip(m.blocks, views(new))]
        memories[arm] = variant
    return memories, filters.maps, extra_seconds


def train(seed, arm, memory, maps, X, labels, order):
    """The recorder observes only the committed training path."""
    weights = memory.anchor.float().clone()
    path = weights.new_empty((N, weights.numel()))
    path[0].copy_(weights)
    events = []

    def finish(b, idx):
        path[2*b-1].copy_(weights)
        row = {}
        status = correct(weights, X.index_select(0, idx).double(),
                         labels.index_select(0, idx).double(), [memory], "mean", row)
        path[2*b].copy_(weights)
        events.append(dict(seed=seed, arm=arm, block=b, status=status, radius=row["radius"],
                           proposed_step=row["step"], proposed_q=row["proxy_mean"],
                           proposed_train_change=row["loss_change"]))

    start = perf_counter()
    fit(X, labels, weights, Schedule(order, finish), None, None, filters=maps)
    seconds = perf_counter()-start
    if len(events) != BLOCKS or not torch.isfinite(path).all():
        raise ArithmeticError("invalid path")
    print("stage", seed, ARMS.index(arm), len(events),
          sum(e["status"] == "accept" for e in events), round(seconds, 2),
          storage_guard(), flush=True)
    return path, events, seconds


def distribution(logits, labels):
    logp = logits.log_softmax(-1)
    ce = -(logp*labels).sum(-1).mean(-1)
    acc = (logp.argmax(-1) == labels.argmax(-1)).double().mean(-1)*100
    return ce, acc, logp


def measure(seed, arm, memory, gm, path, samples, sy, val_old, val_new, vy):
    """All trajectories for the seed are locked. Only aggregate scalars leave this routine."""
    anchor_log = predict(memory.anchor, samples).log_softmax(-1)
    ga = memory.grad()
    rows = []
    for chunk in path.split(12):
        w = chunk.double()
        z = w-memory.anchor
        _, hz = memory.product(z)
        q0 = .5*(z*hz).sum(1)
        sample_ce, _, logp = distribution(predict(w, samples), sy)
        kl = (anchor_log.exp()*(anchor_log-logp)).sum(2).mean(1)
        old_ce, old_acc, _ = distribution(predict(w, val_old), vy)
        new_ce, new_acc, _ = distribution(predict(w, val_new), vy)
        columns = dict(old_ce=old_ce, old_pct=old_acc, new_ce=new_ce, new_pct=new_acc,
                       sample_ce=sample_ce, sample_kl=kl, q0=q0, linear_sample=z @ gm,
                       linear_used=z @ ga)
        values = torch.stack(list(columns.values()), 1).cpu().numpy()
        if not np.isfinite(values).all():
            raise ArithmeticError("nonfinite evaluation")
        for r in values:
            i = len(rows)
            phase = "start" if i == 0 else ("before" if i % 2 else "after")
            rows.append(dict(seed=seed, arm=arm, point=i, block=(i+1)//2, phase=phase,
                             **dict(zip(columns, r.tolist()))))
    return rows


def attribute(points, events):
    for r in events:
        i = 2*r["block"]
        prev, pre, post = points[i-2:i+1]

        def diff(key):
            return post[key]-pre[key]
        r["regular"] = pre["old_ce"]-prev["old_ce"]
        r["correction"] = diff("old_ce")
        r["proxy"] = diff("q0")+diff("linear_used")
        r["linear_diff"] = diff("linear_sample")-diff("linear_used")
        r["kl_error"] = diff("sample_kl")-diff("q0")
        r["residual_error"] = diff("sample_ce")-diff("sample_kl")-diff("linear_sample")
        r["data_diff"] = diff("old_ce")-diff("sample_ce")
        r["new_correction"] = diff("new_ce")
        r["balance_error"] = r["correction"] - sum(r[k] for k in COMPONENTS)
        if abs(r["balance_error"]) > 1e-8:
            raise ArithmeticError("correction decomposition failed")
        if r["status"] == "accept":
            if abs(r["proposed_train_change"]) > 1e-6 or r["proposed_q"] >= 0:
                raise ArithmeticError("acceptance mismatch")
            if abs(r["proposed_q"]-r["proxy"]) > 1e-8:
                raise ArithmeticError("proxy mismatch")
        elif max(abs(diff(k)) for k in ("old_ce", "new_ce", "sample_ce", "sample_kl", "q0")) > 1e-8:
            raise ArithmeticError("rejected correction moved")
    total = points[-1]["old_ce"]-points[0]["old_ce"]
    gap = total-sum(r["regular"]+r["correction"] for r in events)
    if abs(gap) > 1e-8:
        raise ArithmeticError("endpoint decomposition failed")
    return gap


COMPONENTS = ("proxy", "linear_diff", "kl_error", "residual_error", "data_diff")


def reference(seed, arm, points, events):
    prior = Path("outputs/12")
    if not (prior/"trajectory.csv").exists():
        prior = Path("results/12")
    with (prior/"trajectory.csv").open() as f:
        ref = {(r["arm"], int(r["task"])): r for r in csv.DictReader(f)
               if int(r["seed"])==seed and int(r["after"])==2}
    base = float(ref["base", 1]["change"])
    out = dict(base_change=base, base_old_pct=float(ref["base", 1]["accuracy_pct"]),
               base_new_pct=float(ref["base", 2]["accuracy_pct"]), status_mismatch=None,
               max_block_error=None, max_endpoint_error=None)
    if arm == "sample":
        with (prior/"blocks.csv").open() as f:
            earlier = {int(r["block"]): r for r in csv.DictReader(f)
                       if int(r["seed"])==seed and r["arm"]=="mean" and r["task"]=="2"}
        assert len(earlier) == BLOCKS
        keys = (("radius", "radius"), ("proposed_step", "step"), ("proposed_q", "proxy_mean"),
                ("proposed_train_change", "loss_change"))
        errors = []
        count = 0
        for r in events:
            before = earlier[r["block"]]
            count += int(r["status"] != before["status"])
            errors.extend(abs(r[k]-float(before[j])) for k, j in keys if r[k] is not None)
        endpoint = [abs(points[-1][kind+suf]-float(ref["mean", t][k]))
                    for t, kind in ((1, "old"), (2, "new"))
                    for suf, k in (("_ce", "loss"), ("_pct", "accuracy_pct"))]
        out.update(status_mismatch=count, max_block_error=max(errors), max_endpoint_error=max(endpoint))
        print("reference", seed, count, max(errors), max(endpoint), flush=True)
    return out


@torch.no_grad()
def run_seed(seed, X, y):
    with np.load(OUT/f"{seed}.npz", allow_pickle=False) as file:
        first = np.concatenate([file[f"arr_{i}"].ravel() for i in range(3)])
    if first.dtype != np.float32 or first.shape != (89400,):
        raise ValueError("unexpected anchor")
    first = torch.as_tensor(first, device="cuda")
    p1, p2 = permutations(seed)[:2]
    labels = one_hot(torch.as_tensor(y[6000:], device="cuda", dtype=torch.long), 10).float()
    _, rng = batches(seed, 0, len(labels))
    idx = torch.as_tensor(rng.choice(len(labels), 300, replace=False), device="cuda")
    old = torch.as_tensor(inputs(X[6000:], p1), device="cuda")
    memories, maps, extra = prepare(first, old, labels, idx)
    del old
    order = torch.as_tensor(batches(seed, 1, len(labels))[0], device="cuda")
    current = torch.as_tensor(inputs(X[6000:], p2), device="cuda")
    paths = {a: train(seed, a, memories[a], maps, current, labels, order) for a in ARMS}
    print("locked", seed, len(paths), flush=True)
    del current, order
    samples = torch.as_tensor(inputs(X[6000:][idx.cpu().numpy()], p1),
                              device="cuda", dtype=torch.float64)
    val = [torch.as_tensor(inputs(X[:6000], p), device="cuda", dtype=torch.float64)
           for p in (p1, p2)]
    vy = one_hot(torch.as_tensor(y[:6000], device="cuda", dtype=torch.long), 10).double()
    gm, gf = memories["sample"].grad(), memories["full"].grad()
    rows, events, stats = [], [], []
    for arm, (path, batch, seconds) in paths.items():
        points = measure(seed, arm, memories[arm], gm, path, samples, labels[idx].double(),
                         val[0], val[1], vy)
        gap = attribute(points, batch)
        ref = reference(seed, arm, points, batch)
        start, end = points[0], points[-1]
        accepted = [r for r in batch if r["status"]=="accept"]
        total = end["old_ce"]-start["old_ce"]
        sums = {k: sum(r[k] for r in batch)
                for k in ("regular", "correction", *COMPONENTS, "new_correction")}
        stats.append(dict(
            seed=seed, arm=arm, train_seconds=seconds, extra_gradient_seconds=extra if arm=="full" else 0.,
            g_sample=float(gm.norm()), g_full=float(gf.norm()),
            g_cosine=float(gm.dot(gf)/(gm.norm()*gf.norm())),
            accepted=len(accepted), length=sum(r["proposed_step"] for r in accepted),
            harmful=sum(r["correction"]>0 for r in accepted),
            old_start=start["old_ce"], old_final=end["old_ce"], old_change=total,
            old_pct=end["old_pct"], first_drop=start["old_pct"]-end["old_pct"],
            new_pct=end["new_pct"], new_gain=end["new_pct"]-start["new_pct"],
            new_loss_gain=start["new_ce"]-end["new_ce"],
            final_pct=(end["old_pct"]+end["new_pct"])/2,
            extra_damage=total-ref["base_change"], path_error=gap, **sums, **ref))
        rows.extend(points)
        events.extend(batch)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, dict(points=rows, blocks=events, seeds=stats))
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, len(events), len(rows), storage_guard(), flush=True)


def report():
    counts = dict(points=4869, blocks=2430, seeds=9)
    records = [json.loads((DEST/f"{s}.json").read_text()) for s in SEEDS]
    for k, n in counts.items():
        rows = [r for record in records for r in record[k]]
        if len(rows)!=n:
            raise ValueError("incomplete rows")
        dest = DEST/f"{k}.csv"
        if not dest.exists():
            tmp = DEST/f"{k}.{os.getpid()}.part"
            write_csv(tmp, rows)
            tmp.replace(dest)
    grouped = {(r["seed"], r["arm"]): r for record in records for r in record["seeds"]}
    results = {}
    for arm in ARMS:
        cols = ("regular", "correction", "old_change", "extra_damage", "old_pct",
                "new_pct", "new_gain", "final_pct")
        results[arm] = {k: mean(grouped[s, arm][k] for s in SEEDS) for k in cols}
        results[arm]["paired_change_minus_sample"] = [
            grouped[s, arm]["old_change"]-grouped[s, "sample"]["old_change"] for s in SEEDS]
    write_json(DEST/"summary.json", results)


def main():
    if torch.cuda.device_count()!=1:
        raise RuntimeError("select one CUDA device")
    desired = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if desired.startswith("GPU-") and str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-") != desired[4:]:
        raise RuntimeError("device mismatch")
    torch.set_float32_matmul_precision("highest")
    DEST.mkdir(exist_ok=True, parents=True)
    print("start", storage_guard(), flush=True)
    with np.load(CACHE, allow_pickle=False) as data:
        X = (data["x_train"].reshape(60000, 784).astype(np.float32)/255.-.1307)/.3081
        y = data["y_train"]
    for s in SEEDS:
        if (DEST/f"{s}.json").exists():
            print("retained", s, flush=True)
        else:
            run_seed(s, X, y)
    report()
    print("done", storage_guard(), torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
