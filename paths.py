"""Centered functional costs and cumulative protection. See results/14/plan.md."""
import csv
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from blocks import BLOCKS, Schedule, action, evaluate, finite_step, minimum_norm
from engine import OUT, SEEDS, fit, storage_guard, views
from phases import batches
from run import write_csv, write_json
from sample import Memory, flat, gradient, predict
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

ARMS = ("layer", "mean", "local", "total")
DEST = Path("outputs/14")


def solve(gram, offset, radius):
    """Dual of max-affine loss on a unit ball. Check all rows, including inactive ones."""
    n = len(gram)
    scale = np.sqrt(np.diag(gram).max())
    if not np.isfinite(gram).all() or not np.isfinite(offset).all() or radius <= 0:
        raise ArithmeticError("invalid problem")
    if scale <= 1e-12:
        return np.eye(n)[np.argmax(offset)], None
    G = (gram+gram.T)/(2*scale**2)
    h = (offset-offset.max())/(radius*scale)

    def certificate(p):
        if abs(p.sum()-1) > 1e-12 or p.min() < 0 or not np.isfinite(p).all():
            raise ArithmeticError("infeasible weights")
        u = G @ p
        squared = float(p @ u)
        if squared <= 0:
            return np.inf
        norm = np.sqrt(squared)
        return float((h-u/norm).max() - (p @ h-norm))

    if not h.any():
        p, _ = minimum_norm(gram)
        gap = certificate(p)
        if abs(gap) <= 1e-7:
            return p, gap
        if p @ gram @ p <= 1e-24:
            return p, None
    allowed = [i for i in np.argsort(-h, kind="stable") if h[i] >= -2.-1e-12]
    for k in range(1, len(allowed)+1):
        for ids in combinations(allowed, k):
            p = np.zeros(n)
            ix = list(ids)
            if k == 1:
                p[ix] = 1.
            else:
                b = h[ix]
                A = G[np.ix_(ix, ix)]
                try:
                    inv_b, inv_ones = np.linalg.solve(A, np.column_stack((b, np.ones(k)))).T
                except np.linalg.LinAlgError:
                    continue
                den = inv_ones.sum()
                if den <= 0:
                    continue
                center = inv_b.sum()/den
                residual = inv_b-center*inv_ones
                room = 1-(b-center) @ residual
                if room <= 0:
                    continue
                weights = residual + np.sqrt(room/den)*inv_ones
                if weights.min() < -1e-10 or weights.sum() <= 0:
                    continue
                p[ix] = np.maximum(weights, 0.)
                p /= p.sum()
            gap = certificate(p)
            if abs(gap) <= 1e-7:
                return p, gap
    raise ArithmeticError("uncertified direction")


def apply_cost(m, z, layer):
    if not layer:
        return action(m, z)
    return flat([(2/e)*(v @ S) for v, (S, e, _, _) in zip(views(z), m.blocks)])


def correct(w, X, y, memories, arm, row):
    point = w.double()
    g = gradient(point, X, y)
    norm = float(g.norm())
    if not np.isfinite(norm):
        raise ArithmeticError("invalid gradient")
    r = min(.03, .01*norm)
    row.update(radius=r, high=None, top=None, weight_max=None, active=None, weight_l1=None,
               cosine=None, gap=None, step=None, train_change=None, mean_q=None,
               max_q=None, total_q=None)
    if norm <= 1e-12:
        return "stationary"
    u = -g/norm
    z = torch.stack([point-m.anchor for m in memories])
    B = torch.stack([apply_cost(m, v, arm=="layer") for m, v in zip(memories, z)])
    cost = .5*(B*z).sum(1)
    if not torch.isfinite(cost).all():
        raise ArithmeticError("nonfinite historical cost")
    row.update(high=float(cost.max()), top=int(cost.argmax())+1)
    V = B-(B @ u)[:, None]*u
    average = V.mean(0)
    d = average
    if arm in ("local", "total"):
        offset = cost.cpu().numpy() if arm=="total" else np.zeros(len(memories))
        p, gap = solve((V @ V.T).cpu().numpy(), offset, r)
        if len(p)>1:
            d = V.new_tensor(p) @ V
        row.update(gap=gap, weight_max=float(p.max()), active=int((p>1e-8).sum()),
                   weight_l1=float(np.abs(p-1/len(p)).sum()))
    length = float(d.norm())
    if not np.isfinite(length):
        raise ArithmeticError("invalid direction")
    if length <= 1e-12:
        return "zero"
    if arm in ("local", "total") and row["gap"] is None:
        raise ArithmeticError("unverified nonzero direction")
    v = -d/length
    if arm in ("local", "total") and average.norm() > 1e-12:
        row["cosine"] = float(-average.dot(v)/average.norm())
    result = finite_step(point, X, y, u, v, r)
    if result is None:
        return "bracket"
    candidate, error = result
    delta = candidate.double()-point
    q = B @ delta + .5*torch.stack([delta.dot(apply_cost(m, delta, arm=="layer"))
                                    for m in memories])
    if not torch.isfinite(q).all():
        raise ArithmeticError("invalid prediction")
    row.update(step=float(delta.norm()), train_change=error, mean_q=float(q.mean()),
               max_q=float(q.max()), total_q=float((cost+q).max()-cost.max()))
    if abs(error) > 1e-6:
        return "mismatch"
    key = {"local": "max_q", "total": "total_q"}.get(arm, "mean_q")
    if row[key] >= 0:
        return "proxy"
    w.copy_(candidate)
    return "accept"


def train(seed, arm, X, y, first):
    labels = one_hot(torch.as_tensor(y, dtype=torch.long, device="cuda"), 10).float()
    w = torch.as_tensor(first, device="cuda").clone()
    history = Matched("ridge", views(w))
    memories, events, stages, costs = [], [], [], {}
    snapshots = [np.concatenate([v.ravel() for v in initialize(seed)])]
    for t, p in enumerate(permutations(seed)):
        start = perf_counter()
        current = torch.as_tensor(inputs(X, p), device="cuda")
        order, rng = batches(seed, t, len(y))
        begin = len(events)

        def finish(block, idx):
            row = dict(seed=seed, arm=arm, task=t+1, block=block)
            row["status"] = correct(w, current.index_select(0, idx).double(),
                                    labels.index_select(0, idx).double(), memories, arm, row)
            events.append(row)

        if t:
            schedule = Schedule(torch.as_tensor(order, device="cuda"), finish)
            fit(current, labels, w, schedule, None, None, filters=history.maps)
        snapshots.append(w.cpu().numpy().copy())
        for j, m in enumerate(memories, 1):
            z = w.double()-m.anchor
            costs[t+1, j] = .5*float(z.dot(apply_cost(m, z, arm=="layer")))
        costs[t+1, t+1] = 0.
        if t<9:
            idx = torch.as_tensor(rng.choice(len(y), 300, replace=False), device="cuda")
            x = current.index_select(0, idx)
            history.append(views(w), x)
            # Same moment builder and its consistency check as in study 13.
            # Discard the supervised gradient before the next task.
            m = Memory(w.double(), x.double(), labels[idx].double())
            m.blocks = [(S, e, R if arm!="layer" else None, None) for S, e, R, _ in m.blocks]
            memories.append(m)
            del x
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        count = len(events)-begin
        if count != (BLOCKS if t else 0):
            raise ArithmeticError("unexpected schedule")
        accepted = sum(r["status"]=="accept" for r in events[begin:])
        stages.append(dict(seed=seed, arm=arm, after=t+1, blocks=count,
                           accepted=accepted, seconds=seconds))
        print("stage", seed, ARMS.index(arm), t+1, count, accepted, round(seconds, 2),
              storage_guard(), flush=True)
        del current
    return np.stack(snapshots), events, stages, costs


def add_kl(seed, models, valid, trajectory, history):
    for arm, snapshots in models.items():
        rows = {(r["after"], r["task"]): r for r in trajectory if r["arm"] == arm}
        weights = torch.as_tensor(snapshots, device="cuda", dtype=torch.float64)
        for j, p in enumerate(permutations(seed), 1):
            x = torch.as_tensor(inputs(valid, p), device="cuda", dtype=torch.float64)
            logp = predict(weights[j:], x).log_softmax(-1)
            drift = (logp[0].exp()*(logp[0]-logp)).sum(2).mean(1).tolist()
            for i, value in enumerate(drift, j):
                rows[i, j].update(held_kl=value, proxy=history[arm][i, j])


def previous(number):
    folder = Path("outputs")/number
    return folder if (folder/"seeds.csv").exists() else Path("results")/number


def compare(seed, events, trajectory):
    prior = previous("13")
    with (prior/"blocks.csv").open() as f:
        ref = {int(r["block"]): r for r in csv.DictReader(f)
               if int(r["seed"])==seed and r["arm"]=="center"}
    with (prior/"seeds.csv").open() as f:
        first, = [r for r in csv.DictReader(f) if r["arm"]=="center" and int(r["seed"])==seed]
    pairs = [r for r in events if r["task"]==2 and r["arm"]=="mean"]
    assert len(ref)==len(pairs)==BLOCKS
    cols = (("radius", "radius"), ("step", "proposed_step"), ("train_change", "proposed_train_change"),
            ("mean_q", "proposed_q"))
    errors = [abs(r[k]-float(ref[r["block"]][l])) for r in pairs for k, l in cols]
    count = sum(r["status"]!=ref[r["block"]]["status"] for r in pairs)
    old, new = [r for r in trajectory if r["arm"]=="mean" and r["after"]==2]
    ends = [abs(old["loss"]-float(first["old_final"])),
            abs(old["accuracy_pct"]-float(first["old_pct"])),
            abs(new["accuracy_pct"]-float(first["new_pct"]))]
    print("reference", seed, count, max(errors), max(ends), flush=True)
    return dict(seed=seed, mismatches=count, block_error=max(errors), endpoint_error=max(ends))


@torch.no_grad()
def run_seed(seed, X, y):
    with np.load(OUT/f"{seed}.npz", allow_pickle=False) as file:
        first = np.concatenate([file[f"arr_{i}"].ravel() for i in range(3)])
    if first.dtype != np.float32 or first.shape != (89400,):
        raise ValueError("unexpected anchor")
    models, history, events, stages = {}, {}, [], []
    for arm in ARMS:
        models[arm], decisions, boundaries, history[arm] = train(seed, arm, X[6000:], y[6000:], first)
        events.extend(decisions)
        stages.extend(boundaries)
    def one(arm):
        return [r["status"] for r in events if r["arm"]==arm and r["task"]==2]
    for other in ("local", "total"):
        np.testing.assert_array_equal(models["mean"][:3], models[other][:3])
        if one(other)!=one("mean"):
            raise ArithmeticError("single-task discrepancy")
    print("locked", seed, len(events), len(stages), flush=True)
    trajectory, scores = evaluate(seed, models, X[:6000], y[:6000])
    add_kl(seed, models, X[:6000], trajectory, history)
    with (previous("12")/"seeds.csv").open() as f:
        base, = [r for r in csv.DictReader(f) if r["arm"]=="base" and int(r["seed"])==seed]
    for row in scores:
        group = [s for s in stages if s["arm"]==row["arm"]]
        row.update(seconds=sum(s["seconds"] for s in group),
                   accepted=sum(s["accepted"] for s in group),
                   base_mean=float(base["mean_damage"]), base_worst=float(base["worst_damage"]),
                   base_final=float(base["final_pct"]))
    prior = compare(seed, events, trajectory)
    payload = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores, checks=[prior])
    tmp = DEST/f"{seed}.part"
    write_json(tmp, payload)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=29160, stages=120, trajectory=660, seeds=12, checks=3)
    data = [json.loads((DEST/f"{s}.json").read_text()) for s in SEEDS]
    for key, expected in counts.items():
        rows = [r for group in data for r in group[key]]
        if len(rows) != expected:
            raise ArithmeticError("incomplete data")
        dest = DEST/f"{key}.csv"
        if not dest.exists():
            tmp = DEST/f"{key}.{os.getpid()}.part"
            write_csv(tmp, rows)
            tmp.replace(dest)
    scores = {(r["seed"], r["arm"]): r for group in data for r in group["seeds"]}
    results = {}
    for left, right, metric in (("total", "local", "worst_damage"), ("total", "base", "worst_damage"),
                                ("mean", "base", "mean_damage"), ("mean", "layer", "mean_damage")):
        ref = {"mean_damage": "base_mean", "worst_damage": "base_worst"}[metric]
        d = [scores[s, left][metric] - (scores[s, left][ref] if right=="base" else scores[s, right][metric])
             for s in SEEDS]
        results[f"{left}_minus_{right}"] = dict(metric=metric, differences=d, mean=mean(d))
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
