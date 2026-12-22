"""Study 17. Calibrate historical prediction costs under filtered updates."""
import csv
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from blocks import BLOCKS, Schedule, action, evaluate
from engine import OUT, SEEDS, fit, storage_guard, views
from panels import factors, groups
from paths import add_kl, correct, previous
from regions import activations
from run import write_csv, write_json
from sample import predict
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/17")
ARMS = ("response", "flat", "rescale", "direct")
TOL = 1e-8


def calibrated(x, S, energy, history, index):
    """Use the actual regular-update map after appending this anchor."""
    n, dim = x.shape
    eye = torch.eye(dim, device=S.device, dtype=S.dtype)
    alpha = float(history.coefficients[index])
    beta = alpha/(n*energy)
    system = eye + alpha*history.D[index]
    raw = torch.as_tensor(history.maps[index], device=S.device, dtype=S.dtype)
    F = (raw+raw.T)*.5
    M = F.T @ F
    projected = x @ F.T
    leverage = beta*(projected*x).sum(1)
    if not (torch.isfinite(leverage).all() and leverage.min()>=0 and leverage.max()<1):
        raise ArithmeticError("invalid leverage")
    deleted = projected/(1-leverage[:, None])
    a = projected.square().sum()/n
    b = deleted.square().sum()/n
    delta = b-a
    if not (a>0 and delta>=0 and beta>0):
        raise ArithmeticError("invalid response")
    # Check the most influential deletion by solving its linear system.
    k = int(leverage.argmax())
    alt = torch.linalg.solve(system-beta*torch.outer(x[k], x[k]), x[k])
    deletion_error = (alt-deleted[k]).abs().max()
    weights = (1-leverage).square().reciprocal()-1
    C = dict(response=(delta/M.square().sum())*M,
             flat=(delta/M.trace())*eye,
             rescale=(delta/a)*S,
             direct=(x.T @ (x*weights[:, None]))/n)
    C["direct"] = .5*(C["direct"]+C["direct"].T)
    targets = {name: S+c for name,c in C.items()}
    probes = {name: (M*q).sum() for name,q in targets.items()}
    norms = {name: c.norm() for name,c in C.items()}
    residual = (F @ targets["direct"] @ F.T - (deleted.T @ deleted)/n).abs().max()
    diagnostics = dict(original=a, corrected=b, extra=delta, peak=leverage.max(),
                       avg=leverage.mean(), deletion_error=deletion_error,
                       direct_error=residual, filter_error=(system @ F-eye).abs().max(),
                       probe_error=((M*S).sum()-a).abs())
    diagnostics.update({"target_"+k: v for k,v in probes.items()})
    diagnostics.update({"norm_"+k: v for k,v in norms.items()})
    stats = dict(zip(diagnostics, torch.stack(list(diagnostics.values())).tolist()))
    if not np.isfinite(list(stats.values())).all():
        raise ArithmeticError("nonfinite statistics")
    if (max(v for k,v in stats.items() if k.endswith("_error"))>TOL
            or any(abs(stats["target_"+k]-stats["corrected"])>TOL for k in ARMS)
            or any(stats["norm_response"]>stats["norm_"+k]+TOL for k in ARMS)):
        raise ArithmeticError("calibration check failed")
    return targets, M, stats


def write_anchor(w, x, history, arm):
    history.append(views(w), x)
    m = factors(w, x)
    selected, checks = [], []
    for i, (h, (S, e, R, _)) in enumerate(zip(activations(m.anchor, x.double()), m.blocks)):
        candidates, _, info = calibrated(h, S, e, history, i)
        selected.append((candidates[arm], e, R, None))
        checks.append(info)
    m.blocks = selected
    return m, checks


def train(seed, arm, X, y, first):
    labels = one_hot(torch.as_tensor(y, dtype=torch.long, device="cuda"), 10).float()
    w = torch.as_tensor(first, device="cuda").clone()
    history = Matched("ridge", views(w))
    snapshots = [np.concatenate([v.ravel() for v in initialize(seed)])]
    memories, events, stages, costs = [], [], [], {}
    calibrations = {}
    for t, p in enumerate(permutations(seed)):
        start = perf_counter()
        current = torch.as_tensor(inputs(X, p), device="cuda")
        order, ids = groups(seed, t, len(y))
        begin = len(events)

        def finish(block, idx):
            row = dict(seed=seed, arm=arm, task=t+1, block=block)
            row["status"] = correct(w, current.index_select(0, idx).double(),
                                    labels.index_select(0, idx).double(), memories, "mean", row)
            events.append(row)

        if t:
            schedule = Schedule(torch.as_tensor(order, device="cuda"), finish)
            fit(current, labels, w, schedule, None, None, filters=history.maps)
        snapshots.append(w.cpu().numpy().copy())
        for j, m in enumerate(memories, start=1):
            z = w.double()-m.anchor
            costs[t+1, j] = .5*float(z.dot(action(m, z)))
        costs[t+1, t+1] = 0.
        if t<9:
            samples = current.index_select(0, torch.as_tensor(ids[0], device="cuda"))
            memory, calibrations[t+1] = write_anchor(w, samples, history, arm)
            memories.append(memory)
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
    return np.stack(snapshots), events, stages, costs, calibrations



def diagnose(seed, arm, snapshots, X, trajectory, saved):
    """Rebuild all four matrices for each anchor only after the trajectories are locked."""
    device = "cuda"
    points = torch.as_tensor(snapshots, device=device, dtype=torch.float64)
    filters = Matched("ridge", views(points[1]))
    rows = {(r["after"], r["task"]): r for r in trajectory if r["arm"]==arm}
    anchors, layers, comparisons = [], [], []
    for j, p in enumerate(permutations(seed)[:-1], 1):
        _, (a, _, c) = groups(seed, j-1, len(X)-6000)
        xa, xc, xv = [torch.as_tensor(inputs(data, p), device=device, dtype=torch.float64)
                      for data in (X[6000:][a], X[6000:][c], X[:6000])]
        filters.append(views(points[j]), xa)
        m = factors(points[j], xa)
        drift = []
        for x in (xa, xc):
            lp = predict(points[j:], x).log_softmax(-1)
            drift.append((lp[0].exp()*(lp[0]-lp)).sum(-1).mean(-1).tolist())
        matrices = []
        parts = zip(activations(points[j], xa), activations(points[j], xv), m.blocks)
        for i, (h, hv, (S, e, R, _)) in enumerate(parts):
            Sv = hv.T @ hv/len(hv)
            candidates, M, info = calibrated(h, S, e, filters, i)
            gap = max(abs(v-saved[j][i][k]) for k,v in info.items())
            held = float((M*Sv).sum())
            if gap>TOL or not np.isfinite(held) or held<=0:
                raise ArithmeticError("invalid anchor reconstruction")
            anchors.append(dict(seed=seed, arm=arm, task=j, layer=i+1, dim=len(S),
                                **info, held=held, rebuild_error=gap))
            matrices.append((R, M, dict(original=S, held_input=Sv, **candidates)))
        for t in range(j+1, 11):
            key = dict(seed=seed, arm=arm, after=t, task=j)
            totals = dict.fromkeys(("original", "held_input")+ARMS, 0.)
            parts = zip(views(points[t]-points[j]), matrices)
            for i, (z, (R, M, choices)) in enumerate(parts, 1):
                B = z.T @ (R @ z)
                values = torch.stack([.5*(S*B).sum() for S in choices.values()]).tolist()
                costs = dict(zip(choices, values))
                cosine = float((B*M).sum()/(B.norm()*M.norm()).clamp_min(1e-100))
                if not np.isfinite(values+[cosine]).all() or not -TOL<=cosine<=1+TOL:
                    raise ArithmeticError("invalid displacement")
                if any(costs[k]+TOL<costs["original"] for k in ARMS):
                    raise ArithmeticError("negative increment")
                layers.append(dict(**key, layer=i, **costs, cosine=cosine))
                for k in totals:
                    totals[k] += costs[k]
            r = rows[t, j]
            gap = totals[arm]-r["proxy"]
            if abs(gap)>TOL:
                raise ArithmeticError("inconsistent cost")
            comparisons.append(dict(**key, **totals, kl_a=drift[0][t-j], kl_c=drift[1][t-j],
                                    held_kl=r["held_kl"], change=r["change"],
                                    proxy=r["proxy"], balance_error=gap))
    return anchors, layers, comparisons


@torch.no_grad()
def run_seed(seed, X, y):
    with np.load(OUT/f"{seed}.npz", allow_pickle=False) as file:
        first = np.concatenate([file[f"arr_{i}"].ravel() for i in range(3)])
    if first.dtype != np.float32 or first.shape != (89400,):
        raise ValueError("unexpected anchor")
    models, history, events, stages, checked = {}, {}, [], [], {}
    for arm in ARMS:
        path, batch, boundaries, costs, saved = train(seed, arm, X[6000:], y[6000:], first)
        models[arm], history[arm], checked[arm] = path, costs, saved
        events.extend(batch)
        stages.extend(boundaries)
        for r, ref in zip(saved[1], checked[ARMS[0]][1]):
            if any(abs(r[k]-v)>TOL for k,v in ref.items()):
                raise ArithmeticError("inconsistent first anchor")
    print("locked", seed, len(events), len(stages), flush=True)
    trajectory, scores = evaluate(seed, models, X[:6000], y[:6000])
    add_kl(seed, models, X[:6000], trajectory, history)
    anchors, moments, coverage = [], [], []
    for row in scores:
        arm = row["arm"]
        group = [s for s in stages if s["arm"]==arm]
        row.update(seconds=sum(s["seconds"] for s in group),
                   accepted=sum(s["accepted"] for s in group))
        checks, layers, comparisons = diagnose(seed, arm, models[arm], X, trajectory, checked[arm])
        anchors.extend(checks)
        moments.extend(layers)
        coverage.extend(comparisons)
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  anchors=anchors, moments=moments, coverage=coverage)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, result)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=29160, stages=120, trajectory=660, seeds=12,
                  anchors=324, moments=1620, coverage=540)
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
    for number, names in (("12", ("base",)), ("14", ("mean",))):
        with (previous(number)/"seeds.csv").open() as f:
            for r in csv.DictReader(f):
                if r["arm"] in names:
                    scores[int(r["seed"]), r["arm"]] = {k: float(r[k]) for k in
                                                        ("worst_damage", "mean_damage", "final_pct")}
    results = {}
    pairs = [(a, b) for a in ARMS for b in ("mean", "base")]
    for left, right in pairs+[("response", b) for b in ARMS[1:]]:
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
