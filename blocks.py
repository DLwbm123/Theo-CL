"""Continuous corrections after full training blocks. See results/12/plan.md."""
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from engine import OUT, SEEDS, fit, storage_guard, views
from run import write_csv, write_json
from sample import Memory, flat, gradient, loss, predict
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/12")
ARMS = ("base", "anchor", "mean", "worst")
BLOCKS = 270
GROUPS = 20  # engine.fit replays five minibatches per graph


def minimum_norm(gram):
    """Minimize p'Gp on a simplex by solving on successive active faces."""
    n = len(gram)
    p = np.full(n, 1. / n)
    scale = np.max(np.diag(gram))
    if not np.isfinite(gram).all():
        raise ArithmeticError("invalid Gram matrix")
    if scale == 0 or n == 1:
        return p, 0.
    G = (gram + gram.T) / (2 * scale)
    active = np.ones(n, dtype=bool)
    for _ in range(10 * n * n):
        ids = np.flatnonzero(active)
        # Minimize on the affine hull. If infeasible, stop at the first face.
        A = np.ones((len(ids)+1, len(ids)+1))
        A[:-1, :-1] = G[np.ix_(ids, ids)]
        A[-1, -1] = 0.
        rhs = np.zeros(len(A))
        rhs[-1] = 1.
        target = np.zeros(n)
        target[ids] = np.linalg.lstsq(A, rhs, rcond=None)[0][:-1]
        neg = np.flatnonzero(target < -1e-12)
        if len(neg):
            step = np.min(p[neg] / (p[neg] - target[neg]))
            p += step * (target-p)
            p[p < 1e-13] = 0.
            p /= p.sum()
            active = p > 0
            continue
        p = target.clip(min=0.)
        p /= p.sum()
        z = G @ p
        gap = float(p @ z - z.min())
        if gap <= 1e-10:
            if abs(p.sum()-1) > 1e-12 or p.min() < 0 or gap < -1e-10:
                raise ArithmeticError("infeasible solution")
            return p, gap
        active[np.argmin(z)] = True
    raise ArithmeticError("no simplex certificate")


def action(memory, vector):
    """Block-diagonal curvature times a flat vector, with no dense Hessian."""
    return flat([R @ (v @ S) for v, (S, _, R, _) in zip(views(vector), memory.blocks)])


def finite_step(w, X, y, u, v, radius):
    """Match the actual loss at the current endpoint, then round for writeback."""
    base = loss(w, X, y)[0]
    l_minus, l_plus = loss(torch.stack((w-radius*u, w+radius*u)), X, y)
    if not torch.isfinite(torch.stack((base, l_minus, l_plus))).all():
        raise ArithmeticError("invalid bracket")
    if not (l_minus >= base >= l_plus):
        return None

    def move(c):
        return w + radius * (c*u + (1-c.square()).clamp_min(0).sqrt()*v)

    lo, hi = w.new_tensor(-1.), w.new_tensor(1.)
    for _ in range(24):
        c = (lo+hi) * .5
        high_loss = loss(move(c), X, y)[0] > base
        lo, hi = torch.where(high_loss, c, lo), torch.where(high_loss, hi, c)
    point = move((lo+hi) * .5).float()
    error = float(loss(point.double(), X, y)[0] - base)
    if not np.isfinite(error):
        raise ArithmeticError("invalid finite gain")
    return point, error


def correct(weights, X, y, history, arm, row):
    w = weights.double()
    g = gradient(w, X, y)
    norm = float(g.norm())
    if not np.isfinite(norm):
        raise ArithmeticError("invalid current gradient")
    radius = min(.03, .01*norm)
    row.update(radius=radius, shift=None, cosine=None, gap=None, tangent_max=None,
               step=None, loss_change=None, proxy_mean=None, proxy_max=None)
    if norm <= 1e-12:
        return "stationary"
    u = -g/norm
    at_anchor = torch.stack([m.grad() for m in history])
    B = at_anchor + torch.stack([action(m, w-m.anchor) for m in history])
    proposal = at_anchor if arm == "anchor" else B
    V = proposal - (proposal @ u)[:, None]*u
    uniform = V.mean(0)
    d = uniform
    if arm == "worst":
        p, gap = minimum_norm((V @ V.T).cpu().numpy())
        row.update(shift=float(np.abs(p-1/len(p)).sum()), gap=gap)
        if len(p) > 1:
            d = V.new_tensor(p) @ V
    magnitude = float(d.norm())
    if not np.isfinite(magnitude):
        raise ArithmeticError("invalid direction")
    if magnitude <= 1e-12:
        return "zero"
    v = -d/magnitude
    if arm == "worst" and uniform.norm() > 1e-12:
        row["cosine"] = float(-uniform.dot(v)/uniform.norm())
    row["tangent_max"] = float((B @ v).max())
    if arm == "worst" and row["tangent_max"] >= 0:
        return "conflict"
    result = finite_step(w, X, y, u, v, radius)
    if result is None:
        return "bracket"
    point, error = result
    delta = point.double()-w
    q = B @ delta + .5*torch.stack([delta.dot(action(m, delta)) for m in history])
    if not torch.isfinite(q).all():
        raise ArithmeticError("invalid predicted changes")
    row.update(step=float(delta.norm()), loss_change=error, proxy_mean=float(q.mean()),
               proxy_max=float(q.max()))
    if abs(error) > 1e-6:
        return "mismatch"
    if row["proxy_max" if arm == "worst" else "proxy_mean"] >= 0:
        return "proxy"
    weights.copy_(point)
    return "accept"


class Schedule:
    """Invoke a callback between graph replays, outside capture and warmup."""
    def __init__(self, order, callback):
        if order.shape != (BLOCKS * GROUPS, 5, 10):
            raise ValueError("unexpected training schedule")
        self.order = order
        self.callback = callback

    def __getitem__(self, idx):
        return self.order[idx]

    def unbind(self):
        for i, group in enumerate(self.order.unbind(), start=1):
            yield group
            if i % GROUPS == 0:
                self.callback(i//GROUPS, self.order[i-GROUPS:i].reshape(-1))


@torch.no_grad()
def train(seed, arm, X, y, first):
    weights = torch.as_tensor(first, device="cuda").clone()
    labels = one_hot(torch.as_tensor(y, dtype=torch.long, device="cuda"), 10).float()
    history = Matched("ridge", views(weights))
    memories, events, stages = [], [], []
    snapshots = [np.concatenate([v.ravel() for v in initialize(seed)])]
    for t, p in enumerate(permutations(seed)):
        start = perf_counter()
        current = torch.as_tensor(inputs(X, p), device="cuda")
        rng = np.random.default_rng([seed, t, 501])
        order = np.stack([rng.permutation(len(y)) for _ in range(5)]).reshape(-1, 5, 10)
        begin = len(events)

        def finish(block, idx):
            row = dict(seed=seed, arm=arm, task=t+1, block=block)
            row["status"] = correct(weights, current.index_select(0, idx).double(),
                                    labels.index_select(0, idx).double(), memories, arm, row)
            events.append(row)

        if t:
            order = torch.as_tensor(order, device="cuda")
            schedule = order if arm == "base" else Schedule(order, finish)
            fit(current, labels, weights, schedule, None, None, filters=history.maps)
        snapshots.append(weights.cpu().numpy().copy())
        if t < 9:
            idx = torch.as_tensor(rng.choice(len(y), 300, replace=False), device="cuda")
            samples = current.index_select(0, idx)
            history.append(views(weights), samples)
            if arm != "base":
                memories.append(Memory(weights.double(), samples.double(), labels[idx].double()))
            del samples
        torch.cuda.synchronize()
        count = len(events) - begin
        if count != (BLOCKS if t and arm != "base" else 0):
            raise ArithmeticError("incomplete schedule")
        seconds = perf_counter() - start
        accepted = sum(e["status"] == "accept" for e in events[begin:])
        stages.append(dict(seed=seed, arm=arm, after=t+1, blocks=count,
                           accepted=accepted, seconds=seconds))
        print("stage", seed, ARMS.index(arm), t+1, "steps", count, "accepted", accepted,
              "seconds", round(seconds, 2), "bytes", storage_guard(), flush=True)
        del current, order
    return np.stack(snapshots), events, stages

@torch.no_grad()
def evaluate(seed, models, X, y):
    """All four trajectories for this seed have been fixed before entry."""
    rows, metrics = [], []
    target = torch.as_tensor(y, dtype=torch.long, device="cuda")
    for arm, snapshots in models.items():
        points = torch.as_tensor(snapshots, dtype=torch.float64, device="cuda")
        acc = np.full((11, 10), np.nan)
        ce = np.full_like(acc, np.nan)
        for j, p in enumerate(permutations(seed)):
            x = torch.as_tensor(inputs(X, p), dtype=torch.float64, device="cuda")
            logits = predict(points[j:], x)
            acc[j:, j] = (logits.argmax(-1) == target).double().mean(-1).cpu().numpy()*100
            labels = one_hot(target, 10).double()
            ce[j:, j] = (logits.logsumexp(-1)-(logits*labels).sum(-1)).mean(-1).cpu().numpy()
            for i in range(j+1, 11):
                rows.append(dict(seed=seed, arm=arm, after=i, task=j+1, pre_pct=acc[j, j],
                                 pre_loss=ce[j, j], accuracy_pct=acc[i, j], loss=ce[i, j],
                                 change=ce[i, j]-ce[j+1, j]))
        learned = acc[1:].diagonal()
        past = learned[:-1]
        damage = ce[-1, :-1]-ce[1:].diagonal()[:-1]
        peak = np.nanmax(np.where(np.tri(9, dtype=bool), acc[1:10, :9], np.nan), axis=0)
        metrics.append(dict(seed=seed, arm=arm, mean_damage=damage.mean(),
                            worst_damage=damage.max(), worst_task=int(damage.argmax())+1,
                            old_loss=ce[-1, :-1].mean(), acquired_loss=ce[1:].diagonal()[:-1].mean(),
                            final_pct=acc[-1].mean(), old_pct=acc[-1, :-1].mean(),
                            new_pct=acc[-1, -1], acquired_pct=learned.mean(),
                            gain_pp=(learned-acc.diagonal()).mean(),
                            forgetting_pp=(peak-acc[-1, :-1]).mean(),
                            bwt_pp=(acc[-1, :-1]-past).mean()))
    return rows, metrics


def run_seed(seed, X, y):
    with np.load(OUT/f"{seed}.npz", allow_pickle=False) as file:
        first = np.concatenate([file[f"arr_{i}"].ravel() for i in range(3)])
    if first.dtype != np.float32 or first.shape != (89400,):
        raise ValueError("unexpected anchor")
    models, events, stages = {}, [], []
    for arm in ARMS:
        models[arm], decisions, boundaries = train(seed, arm, X[6000:], y[6000:], first)
        events.extend(decisions)
        stages.extend(boundaries)
    np.testing.assert_array_equal(models["mean"][:3], models["worst"][:3])
    one = [[d["status"] for d in events if d["arm"] == arm and d["task"] == 2]
           for arm in ("mean", "worst")]
    if one[0] != one[1]:
        raise ArithmeticError("one-task decisions diverged")
    print("locked", seed, len(events), len(stages), flush=True)
    trajectory, scores = evaluate(seed, models, X[:6000], y[:6000])
    for row in scores:
        group = [st for st in stages if st["arm"] == row["arm"]]
        row.update(seconds=sum(st["seconds"] for st in group),
                   accepted=sum(st["accepted"] for st in group))
    payload = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, payload)
    tmp.replace(DEST/f"{seed}.json")


def report():
    sizes = dict(blocks=21870, stages=120, trajectory=660, seeds=12)
    data = {name: [] for name in sizes}
    for seed in SEEDS:
        record = json.loads((DEST/f"{seed}.json").read_text())
        for name in sizes:
            if {d["seed"] for d in record[name]} != {seed}:
                raise ArithmeticError("seed mismatch")
            data[name].extend(record[name])
    for name, size in sizes.items():
        if len(data[name]) != size:
            raise ArithmeticError("row count mismatch")
        dest = DEST/f"{name}.csv"
        if not dest.exists():
            tmp = DEST/f"{name}.{os.getpid()}.part"
            write_csv(tmp, data[name])
            tmp.replace(dest)
    summary = {}
    for left, right, key in (("mean", "base", "mean_damage"),
                             ("worst", "mean", "worst_damage"),
                             ("mean", "anchor", "mean_damage")):
        table = {(r["seed"], r["arm"]): r[key] for r in data["seeds"]}
        diff = [table[s, left]-table[s, right] for s in SEEDS]
        summary[f"{left}_minus_{right}"] = dict(metric=key, differences=diff, mean=np.mean(diff))
    write_json(DEST/"summary.json", summary)


def check_solver():
    for vectors, target in (([[1., 0.], [0., 2.]], [.8, .2]),
                            ([[1., 0.], [2., 0.]], [1., 0.]),
                            ([[1., 0.], [-1., 0.]], [.5, .5])):
        V = np.asarray(vectors)
        p, _ = minimum_norm(V @ V.T)
        np.testing.assert_allclose(p, target, atol=1e-10, rtol=0)


def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select one CUDA device")
    device = torch.cuda.get_device_properties(0)
    desired = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if desired.startswith("GPU-") and str(device.uuid).removeprefix("GPU-") != desired[4:]:
        raise RuntimeError("device mismatch")
    torch.set_float32_matmul_precision("highest")
    DEST.mkdir(exist_ok=True, parents=True)
    print("start", storage_guard(), flush=True)
    check_solver()
    with np.load(CACHE, allow_pickle=False) as data:
        X = (data["x_train"].reshape(60000, 784).astype(np.float32)/255.-.1307)/.3081
        y = data["y_train"]
    for seed in SEEDS:
        if (DEST/f"{seed}.json").exists():
            print("retained", seed, flush=True)
            continue
        run_seed(seed, X, y)
    report()
    print("done", storage_guard(), torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
