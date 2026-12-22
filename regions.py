"""Study 16. Sensitivity of a retention cost to input moment estimation."""
import csv
import json
from math import sqrt
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from blocks import BLOCKS, Schedule, evaluate, finite_step
from engine import OUT, SEEDS, fit, storage_guard, views
from panels import factors, groups
from paths import add_kl, previous, solve
from run import write_csv, write_json
from sample import flat, gradient, predict
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/16")
ARMS = ("iso", "matched", "adaptive", "iso_max", "adaptive_max")


def activations(w, x):
    A, B, _ = views(w)
    h = (x @ A.T).relu()
    return x, h, (h @ B.T).relu()


def record(w, x):
    m = factors(w, x)
    n = x.shape[0]
    if n < 2:
        raise ValueError("need at least two samples")
    m.radii = []
    for h, (S, _, _, _) in zip(activations(m.anchor, x.double()), m.blocks):
        centered = h.square().sum(1).square().sum()-n*S.square().sum()
        radius = (centered.clamp_min(0)/(n*(n-1))).sqrt()
        if not torch.isfinite(radius):
            raise ArithmeticError("invalid radius")
        m.radii.append(radius)
    return m


def value_slope(m, point, rule, need_slope=True):
    """Evaluate the exact cost. Only the matched proposal freezes a coefficient."""
    values, slopes = [], []
    for z, (S, _, R, _), rho in zip(views(point-m.anchor), m.blocks, m.radii):
        p = R @ z
        zs = z @ S
        base = (p*zs).sum()
        trace = (p*z).sum().clamp_min(0)
        if rule.startswith("iso"):
            gamma = rho/sqrt(z.shape[1])
            extra = gamma*trace
            if need_slope:
                correction = gamma*p
        else:
            # ||Z' R Z||_F^2 = tr((R Z Z')^2), without the large input-side matrix.
            small = p @ z.T
            norm = (small*small.T).sum().clamp_min(0).sqrt()
            extra = rho*norm
            if need_slope:
                if rule=="matched":
                    correction = (extra/trace.clamp_min(1e-100))*p
                else:
                    correction = (rho/norm.clamp_min(1e-100))*(small @ p)
        values.append(.5*(base+extra))
        if need_slope:
            slopes.append(R @ zs + correction)
    return sum(values), flat(slopes) if need_slope else None


def correct(w, X, y, memories, arm, row):
    point = w.double()
    g = gradient(point, X, y)
    norm = float(g.norm())
    if not np.isfinite(norm):
        raise ArithmeticError("invalid gradient")
    r = min(.03, .01*norm)
    row.update(radius=r, before_avg=None, before_max=None, top=None, active=None,
               gap=None, step=None, train_change=None, mean_q=None, max_q=None, total_q=None)
    if norm <= 1e-12:
        return "stationary"
    u = -g/norm
    cost, slopes = zip(*(value_slope(m, point, arm) for m in memories))
    cost = torch.stack(cost)
    B = torch.stack(slopes)
    if not torch.isfinite(cost).all():
        raise ArithmeticError("invalid cost")
    row.update(before_avg=float(cost.mean()), before_max=float(cost.max()), top=int(cost.argmax())+1)
    V = B-(B @ u)[:, None]*u
    worst = arm.endswith("_max")
    if worst:
        p, gap = solve((V @ V.T).cpu().numpy(), cost.cpu().numpy(), r)
        row.update(gap=gap, active=int((p>1e-8).sum()))
        direction = V.new_tensor(p) @ V if len(p)>1 else V.mean(0)
    else:
        direction = V.mean(0)
    length = float(direction.norm())
    if not np.isfinite(length):
        raise ArithmeticError("invalid direction")
    if length <= 1e-12:
        return "zero"
    if worst and row["gap"] is None:
        raise ArithmeticError("missing certificate")
    result = finite_step(point, X, y, u, -direction/length, r)
    if result is None:
        return "bracket"
    candidate, error = result
    actual = candidate.double()
    after = torch.stack([value_slope(m, actual, arm, False)[0] for m in memories])
    if not torch.isfinite(after).all():
        raise ArithmeticError("nonfinite proposal")
    delta = after-cost
    row.update(step=float((actual-point).norm()), train_change=error, mean_q=float(delta.mean()),
               max_q=float(delta.max()), total_q=float(after.max()-cost.max()))
    if abs(error)>1e-6:
        return "mismatch"
    if row["total_q" if worst else "mean_q"] >= 0:
        return "proxy"
    w.copy_(candidate)
    return "accept"


def train(seed, arm, X, y, first):
    labels = one_hot(torch.as_tensor(y, dtype=torch.long, device="cuda"), 10).float()
    w = torch.as_tensor(first, device="cuda").clone()
    history = Matched("ridge", views(w))
    snapshots = [np.concatenate([v.ravel() for v in initialize(seed)])]
    memories, events, stages, costs = [], [], [], {}
    for t, p in enumerate(permutations(seed)):
        start = perf_counter()
        current = torch.as_tensor(inputs(X, p), device="cuda")
        order, ids = groups(seed, t, len(y))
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
        for j, m in enumerate(memories, start=1):
            costs[t+1, j] = float(value_slope(m, w.double(), arm, False)[0])
        costs[t+1, t+1] = 0.
        if t<9:
            samples = current.index_select(0, torch.as_tensor(ids[0], device="cuda"))
            history.append(views(w), samples)
            memories.append(record(w, samples))
            del samples
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        count = len(events)-begin
        if count != (BLOCKS if t else 0):
            raise ArithmeticError("unexpected schedule")
        accepted = sum(r["status"]=="accept" for r in events[begin:])
        stages.append(dict(seed=seed, arm=arm, after=t+1, blocks=count,
                           accepted=accepted, seconds=seconds))
        print("stage", seed, ARMS.index(arm), t+1, count, accepted,
              round(seconds, 2), storage_guard(), flush=True)
        del current
    return np.stack(snapshots), events, stages, costs



def diagnose(seed, arm, snapshots, X, trajectory):
    """After training, rebuild the cost in full input coordinates and change S alone."""
    points = torch.as_tensor(snapshots, device="cuda", dtype=torch.float64)
    rows = {(r["after"], r["task"]): r for r in trajectory if r["arm"]==arm}
    layers, comparisons = [], []
    for j, p in enumerate(permutations(seed)[:-1], 1):
        _, (a, _, c) = groups(seed, j-1, len(X)-6000)
        xa, xc, xv = [torch.as_tensor(inputs(data, p), device="cuda", dtype=torch.float64)
                      for data in (X[6000:][a], X[6000:][c], X[:6000])]
        m = record(points[j], xa)
        valid = [h.T @ h / len(h) for h in activations(points[j], xv)]
        drift = []
        for x in (xa, xc):
            lp = predict(points[j:], x).log_softmax(-1)
            drift.append((lp[0].exp()*(lp[0]-lp)).sum(-1).mean(-1).tolist())
        for t in range(j+1, 11):
            key = dict(seed=seed, arm=arm, after=t, task=j)
            totals = dict(base=0., held_input=0., iso=0., adaptive=0.)
            parts = zip(views(points[t]-points[j]), m.blocks, m.radii, valid)
            for i, (z, (S, _, R, _), rho, Sv) in enumerate(parts, 1):
                B = z.T @ (R @ z)
                base = .5*(S*B).sum()
                dim = len(S)
                distance, radius, q, held, iso, adaptive = torch.stack((
                    (Sv-S).norm(), rho, base, .5*(Sv*B).sum(),
                    base+.5*rho*B.trace()/sqrt(dim), base+.5*rho*B.norm()
                )).tolist()
                if q>iso+1e-8 or iso>adaptive+1e-8 or (distance<=radius and held>adaptive+1e-8):
                    raise ArithmeticError("invalid bound")
                row = dict(**key, layer=i, dim=dim, rho=radius, distance=distance,
                           base=q, held_input=held, iso=iso, adaptive=adaptive)
                layers.append(row)
                for name in totals:
                    totals[name] += row[name]
            r = rows[t, j]
            error = totals["iso" if arm.startswith("iso") else "adaptive"] - r["proxy"]
            if abs(error)>1e-8:
                raise ArithmeticError("inconsistent boundary cost")
            comparisons.append(dict(**key, **totals, kl_a=drift[0][t-j], kl_c=drift[1][t-j],
                                    held_kl=r["held_kl"], change=r["change"],
                                    proxy=r["proxy"], balance_error=error))
    return layers, comparisons


@torch.no_grad()
def run_seed(seed, X, y):
    with np.load(OUT/f"{seed}.npz", allow_pickle=False) as file:
        first = np.concatenate([file[f"arr_{i}"].ravel() for i in range(3)])
    if first.dtype != np.float32 or first.shape != (89400,):
        raise ValueError("unexpected anchor")
    models, history, events, stages = {}, {}, [], []
    for arm in ARMS:
        models[arm], batch, boundaries, history[arm] = train(seed, arm, X[6000:], y[6000:], first)
        events.extend(batch)
        stages.extend(boundaries)
        if arm.endswith("_max"):
            other = arm.removesuffix("_max")
            np.testing.assert_array_equal(models[arm][:3], models[other][:3])
            def decisions(name):
                return [r["status"] for r in events if r["arm"]==name and r["task"]==2]
            if decisions(arm)!=decisions(other):
                raise ArithmeticError("single-task decisions differ")
    print("locked", seed, len(events), len(stages), flush=True)
    trajectory, scores = evaluate(seed, models, X[:6000], y[:6000])
    add_kl(seed, models, X[:6000], trajectory, history)
    moments, coverage = [], []
    for row in scores:
        arm = row["arm"]
        group = [s for s in stages if s["arm"]==arm]
        row.update(seconds=sum(s["seconds"] for s in group),
                   accepted=sum(s["accepted"] for s in group))
        layers, comparisons = diagnose(seed, arm, models[arm], X, trajectory)
        moments.extend(layers)
        coverage.extend(comparisons)
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  moments=moments, coverage=coverage)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, result)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=36450, stages=150, trajectory=825, seeds=15, moments=2025, coverage=675)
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
    for number, names in (("12", ("base",)), ("14", ("mean", "total"))):
        with (previous(number)/"seeds.csv").open() as f:
            for r in csv.DictReader(f):
                if r["arm"] in names:
                    scores[int(r["seed"]), r["arm"]] = {k: float(r[k]) for k in
                                                        ("worst_damage", "mean_damage", "final_pct")}
    results = {}
    pairs = [("adaptive", "iso"), ("adaptive", "mean"), ("adaptive", "matched"),
             ("adaptive_max", "iso_max"), ("adaptive_max", "total")]
    for left, right in pairs+[(a, "base") for a in ARMS]:
        group = {}
        for metric in ("worst_damage", "mean_damage", "final_pct"):
            d = [scores[s, left][metric]-scores[s, right][metric] for s in SEEDS]
            group[metric] = dict(differences=d, mean=mean(d))
        results[f"{left}_minus_{right}"] = group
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
