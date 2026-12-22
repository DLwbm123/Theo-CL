"""Experiment 07. Attribute old-task prediction error along one realized update."""
import json
import math
import os
from pathlib import Path

from engine import OUT, SEEDS, fit, storage_guard, views
from probe import logits, products, inner
from run import write_csv
from train import get_data, inputs, permutations
from theo_cl.sketch import Region, Projection, statistics

import numpy as np
import torch
from torch.nn import functional as F

DEST = Path("outputs/07")


def recover(X, y, seed):
    """Reconstruct the old state and then optimize on task two only."""
    previous = json.loads((OUT/f"{seed}-1.json").read_text())
    if previous["method"] != "choose" or previous["seed"] != seed:
        raise ValueError("trajectory mismatch")
    p, q = permutations(seed)[:2]
    with np.load(OUT/f"{seed}.npz", allow_pickle=False) as saved:
        start = np.concatenate([saved[f"arr_{i}"].ravel() for i in range(3)])
    w = torch.as_tensor(start, device="cuda")
    history = Region((78400, 11000), w.device, True)
    labels = F.one_hot(torch.as_tensor(y, device=w.device, dtype=torch.long), 10).float()
    old = torch.as_tensor(inputs(X, p), device=w.device)
    stats = statistics(old, labels, views(w), seed, 0)
    del old
    row = history.finish(w, stats)
    if row["selected"] != previous["stages"][0]["selected"]:
        raise ArithmeticError("compression branch mismatch")
    rng = np.random.default_rng([seed, 1, 501])
    order = np.stack([rng.permutation(len(y)) for _ in range(5)]).reshape(-1, 5, 10)
    current = torch.as_tensor(inputs(X, q), device=w.device)
    fit(current, labels, w, torch.as_tensor(order, device=w.device), None, Projection(history))
    d = w.double() - history.theta
    h, Z, tau, _ = stats
    linear = float(2*h @ d)
    approx = float((Z.T @ d).square().sum() + sum(
        t*x.square().sum() for t, x in zip(tau, d.split(history.sizes))))
    compressed = float(history.apply(d) @ d)
    if compressed < approx - 1e-9:
        raise ArithmeticError("lost majorization")
    return history.theta, d, linear, approx, compressed, previous["stages"][1]


def analyze(X, y, seed):
    w, d, slope, approx, compressed, original = recover(X, y, seed)
    old = torch.as_tensor(inputs(X, permutations(seed)[0]), device=w.device, dtype=w.dtype)
    target = torch.as_tensor(y, device=w.device, dtype=torch.long)
    params, direction = tuple(views(w)), tuple(views(d))
    Hd, Gd = products(params, direction, old, target)
    h, g = inner(direction, Hd)/2, inner(direction, Gd)/2

    def loss(v):
        return F.cross_entropy(logits(views(v), old), target)

    start, first = torch.func.jvp(loss, (w,), (d,))
    first = float(first)
    rows = []
    for a in (.125, .25, .5, 1.):
        actual = float(loss(w + a*d) - start)
        qh = a*first + a*a*h
        qg = a*first + a*a*g
        qs = a*slope + a*a*approx
        qm = a*slope + a*a*compressed
        parts = [actual-qh, qh-qg, qg-qs, qs-qm]
        row = dict(seed=seed, alpha=a, loss_delta=actual, hessian=qh, ggn=qg,
                   sketch=qs, compressed=qm, linear=a*first,
                   linear_roundoff=a*(first-slope), hessian_quadratic=a*a*h,
                   ggn_quadratic=a*a*g, finite_step=parts[0], model_second=parts[1],
                   sketch_gap=parts[2], compression_gap=parts[3], total_gap=actual-qm,
                   delta_norm=a*float(d.norm()))
        if not all(map(math.isfinite, row.values())) or abs(sum(parts)-(actual-qm)) > 1e-12:
            raise ArithmeticError("invalid attribution")
        if a == 1.:
            print("endpoint", row, "reference", original["proxy"], original["old_sum"])
            if abs(qm-original["proxy"]) > 1e-5 or abs(actual-original["old_sum"]) > 1e-4:
                raise ArithmeticError("reconstruction does not match archived record")
        rows.append(row)
    return rows


def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select one CUDA device")
    card = torch.cuda.get_device_properties(0)
    check = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if check.startswith("GPU-") and str(card.uuid).removeprefix("GPU-") != check[4:]:
        raise RuntimeError("unexpected device")
    torch.set_float32_matmul_precision("highest")
    print("device", card.name, torch.__version__, "bytes", storage_guard())
    DEST.mkdir(exist_ok=True, parents=True)
    X, y, _, _ = get_data()
    rows = []
    for seed in SEEDS:
        path = DEST/f"{seed}.json"
        if not path.exists():
            print("running", seed, "bytes", storage_guard())
            records = analyze(X, y, seed)
            temp = path.with_suffix(".part")
            temp.write_text(json.dumps(records, allow_nan=False))
            temp.replace(path)
        rows.extend(json.loads(path.read_text()))
    write_csv(DEST/"direction.csv", rows)
    print("done", len(rows), "bytes", storage_guard())


if __name__ == "__main__":
    main()
