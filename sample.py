"""Matched finite training gains at common states. See results/11/plan.md."""
import csv
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from engine import SEEDS, fit, storage_guard, views
from run import write_csv, write_json
from theo_cl.data import CACHE
from theo_cl.drift import Filter
from theo_cl.factors import Matched
from train import permutations, inputs

DEST = Path("outputs/11")
RULES = ("layer", "loss", "quadratic")
REDUCTIONS = ("mean", "max")
SHAPES = ((100, 784), (100, 100), (10, 100))


def unpack(x):
    return [a.reshape(-1, *s) for a, s in zip(x.split((78400, 10000, 1000), -1), SHAPES)]


def flat(arrays):
    return torch.cat([v.reshape(-1) for v in arrays])


def predict(w, X):
    a, b, c = unpack(w)
    h = (X @ a.transpose(1, 2)).relu()
    h = (h @ b.transpose(1, 2)).relu()
    return h @ c.transpose(1, 2)


def loss(w, X, y):
    z = predict(w, X)
    return (z.logsumexp(-1) - (z*y).sum(-1)).mean(-1)


def gradient(w, X, y):
    with torch.enable_grad():
        point = w.detach().requires_grad_(True)
        value = loss(point, X, y).sum()
        return torch.autograd.grad(value, point)[0]


class Memory:
    """Each record contains one anchor and aggregated factors only."""

    def __init__(self, weights, samples, labels):
        self.anchor = weights.clone()
        A, B, C = views(weights)
        z1 = samples @ A.T
        z2 = z1.relu() @ B.T
        z3 = z2.relu() @ C.T
        p = z3.softmax(-1)
        n = len(labels)
        J3 = torch.eye(10, device=p.device, dtype=p.dtype).expand(n, -1, -1)
        J2 = C[None] * (z2 > 0)[:, None]
        J1 = (J2 @ B) * (z1 > 0)[:, None]
        self.blocks = []
        for x, z, J in zip((samples, z1.relu(), z2.relu()), (z1, z2, z3), (J1, J2, J3)):
            # Contract the per-example logit Hessian before averaging.
            S = x.T @ x / n
            energy = z.square().sum()/n
            M = p.unsqueeze(2)
            centered = M * (J - (M*J).sum(1, keepdims=True))
            R = (J.transpose(1, 2) @ centered).mean(0)
            g = ((p-labels).unsqueeze(1) @ J).squeeze(1).T @ x / n
            self.blocks.append((S, energy, (R+R.T)/2, g))
        torch.testing.assert_close(self.grad(), gradient(weights, samples, labels),
                                   atol=1e-10, rtol=1e-8)

    def grad(self):
        return flat([b[-1] for b in self.blocks])

    def product(self, x):
        layers, factors = [], []
        for v, (S, norm, R, _) in zip(unpack(x), self.blocks):
            z = v @ S
            layers.append((z*(2/norm)).flatten(1))
            factors.append((R @ z).flatten(1))
        return torch.cat(layers, 1), torch.cat(factors, 1)

    def slopes(self, point):
        L, F = self.product(point-self.anchor)
        return L[0], F[0] + self.grad()

    def absolute(self, point):
        x = point-self.anchor
        L, F = self.product(x)
        return torch.stack((.5*L[0].dot(x), (.5*F[0]+self.grad()).dot(x)))


def pool(memories, w, u, key):
    slopes = [m.slopes(w) for m in memories]
    hu = [m.product(u) for m in memories]
    directions = []
    for kind in range(2):
        for vecs in (torch.stack([s[kind] for s in slopes]),
                     torch.cat([s[kind] for s in hu])):
            directions.append(vecs)
            if len(memories) > 1:
                directions.append(vecs.mean(0, keepdim=True))
    rng = np.random.default_rng([*key, 1102])
    directions.append(w.new_tensor(rng.standard_normal((1, w.numel()))))
    v = torch.cat(directions)
    v = v - (v @ u)[:, None]*u
    norm = v.norm(dim=1)
    keep = norm > 1e-12
    v = v[keep]/norm[keep, None]
    return slopes, torch.cat([v, -v])


def match(w, X, y, norm, u, v):
    base = loss(w, X, y)
    radius = min(.03, .01*float(norm))

    def steps(c):
        return radius*(c[:, None]*u + (1-c.square()).clamp_min(0).sqrt()[:, None]*v)

    for halves in range(13):
        target = .5*(base-loss(w+radius*u, X, y))
        if target.item() > 0 and bool(torch.all(base-loss(w+radius*v, X, y) <= target)):
            break
        radius *= .5
    else:
        raise ArithmeticError("failed to bracket a common finite gain")
    lo = w.new_zeros(len(v))
    hi = torch.ones_like(lo)
    for _ in range(32):
        c = (lo+hi)/2
        above = base-loss(w+steps(c), X, y) >= target
        hi = torch.where(above, c, hi)
        lo = torch.where(above, lo, c)
    x = steps((lo+hi)/2)
    actual = base-loss(w+x, X, y)
    gain_error = float((actual-target).abs().max())
    norm_error = float((x.norm(dim=1)/radius-1).abs().max())
    if not gain_error <= 1e-8 or not norm_error <= 1e-8:
        raise ArithmeticError(("gain or norm mismatch", gain_error, norm_error))
    info = dict(candidates=len(x), radius=radius, target=float(target), halves=halves,
                gain_error=gain_error, norm_error=norm_error)
    return x, actual, info


def decide(memories, w, current, y, key):
    g = gradient(w, current, y)
    norm = g.norm()
    if not norm > 0:
        raise ValueError("zero gradient")
    u = -g/norm
    slopes, vectors = pool(memories, w, u, key)
    x, actual, info = match(w, current, y, norm, u, vectors)
    scores = []
    for memory, (b, a) in zip(memories, slopes):
        L, F = memory.product(x)
        quadratic = .5*(x*F).sum(1)
        layer = x @ b + .5*(x*L).sum(1)
        factor = x @ a + quadratic
        # Check both finite expansions against the original anchors.
        j = len(scores) % len(x)
        exact = memory.absolute(w+x[j])-memory.absolute(w)
        torch.testing.assert_close(torch.stack([layer[j], factor[j]]), exact,
                                   atol=1e-10, rtol=1e-8)
        scores.append(torch.stack((layer, factor, quadratic)))
    array = torch.stack(scores, 2).cpu().numpy()
    if not np.isfinite(array).all():
        raise ArithmeticError("nonfinite predictions")
    choices = {}
    for name, values in zip(RULES, array):
        for which in REDUCTIONS:
            choices[name+"_"+which] = int(getattr(values, which)(axis=1).argmin())
        if len(memories) == 1 and choices[name+"_mean"] != choices[name+"_max"]:
            raise ArithmeticError("single-task reductions differ")
    return w+x, choices, array, actual.cpu().numpy(), (-x @ g).cpu().numpy(), info


def evaluate(models, anchor, old_and_current, labels):
    """Only called after all choices at this point have been fixed."""
    points = torch.cat([anchor[None], models])
    cols = []
    for sample in old_and_current:
        vals = torch.cat([loss(chunk, sample, labels) for chunk in points.split(8)])
        cols.append(vals[1:]-vals[0])
    changed = torch.stack(cols, dim=1).cpu().numpy()
    if not np.isfinite(changed).all():
        raise ArithmeticError("invalid held-out scores")
    return changed[:, :-1], -changed[:, -1]


def probe(memories, weights, X, labels, held, y_held, key):
    s, t, epoch = key
    w = weights.double().clone()
    ids = np.random.default_rng([*key, 1101]).choice(len(X), 256, replace=False)
    idx = torch.as_tensor(ids, device=w.device)
    chosen = decide(memories, w, X[idx].double(), labels[idx].double(), key)
    models, picks, scores, actual, predicted, info = chosen
    old, new = evaluate(models, w, held[:t+1], y_held)
    keycols = dict(seed=s, task=t+1, epoch=epoch)
    average, worst = old.mean(1), old.max(1)
    items = []
    for i in range(len(models)):
        row = dict(**keycols, candidate=i, matched_gain=actual[i],
                   linear_gain=predicted[i], heldout_gain=new[i])
        for j in range(9):
            row[f"old{j+1}"] = old[i, j] if j < t else None
            for name, values in zip(RULES, scores):
                row[f"{name}{j+1}"] = values[i, j] if j < t else None
        items.append(row)
    choices = []
    for name, i in picks.items():
        choices.append(dict(**keycols, rule=name, candidate=i, heldout_gain=new[i],
                            mean_delta=average[i], max_delta=worst[i],
                            worst_task=int(old[i].argmax())+1,
                            mean_regret=average[i]-average.min(),
                            max_regret=worst[i]-worst.min(),
                            mean_vs_uniform=average[i]-average.mean(),
                            max_vs_uniform=worst[i]-worst.mean()))
    row = dict(**keycols, **info, mean_min=average.min(), mean_max=average.max(),
               worst_min=worst.min(), worst_max=worst.max(), uniform_gain=new.mean())
    torch.testing.assert_close(weights.double(), w, atol=0, rtol=0)
    return row, choices, items


def save_csv(name, rows):
    target = DEST/(name+".csv")
    temporary = target.with_suffix(".part")
    temporary.unlink(missing_ok=True)
    write_csv(temporary, rows)
    temporary.replace(target)


def report():
    states, choices, items, boundaries = [], [], [], []
    for s in SEEDS:
        rec = json.loads((DEST/f"{s}.json").read_text())
        for table, field in ((states, "states"), (choices, "choices"),
                             (items, "items"), (boundaries, "boundaries")):
            table.extend(rec[field])
    if (len(states), len(choices), len(items), len(boundaries)) != (
            135, 810, sum(r["candidates"] for r in states), 30):
        raise ValueError("incomplete matched decisions")
    for stem, rows in (("states", states), ("choices", choices), ("candidates", items),
                       ("boundaries", boundaries)):
        save_csv(stem, rows)
    metrics = ("max_regret", "mean_regret", "max_vs_uniform", "mean_vs_uniform",
               "heldout_gain", "mean_delta", "max_delta")
    summary = {}
    for name, tasks in (("all", range(2, 11)), ("one", [2]), ("many", range(3, 11))):
        out = {}
        for rule in sorted({r["rule"] for r in choices}):
            rows = [r for r in choices if r["task"] in tasks and r["rule"] == rule]
            if len(rows) != len(tasks)*15:
                raise ValueError("missing observations")
            out[rule] = {m: [mean(r[m] for r in rows if r["seed"] == s)
                             for s in SEEDS] for m in metrics}
        summary[name] = out
    write_json(DEST/"summary.json", summary)


def train(s, X, y, valid, vy):
    start = perf_counter()
    with np.load(Path("outputs/06")/f"{s}.npz", allow_pickle=False) as file:
        point = np.concatenate([file[f"arr_{i}"].reshape(-1) for i in range(3)])
    w = torch.as_tensor(point, dtype=torch.float32, device="cuda")
    labels = one_hot(torch.as_tensor(y, dtype=torch.long, device="cuda"), 10).float()
    vy = one_hot(torch.as_tensor(vy, dtype=torch.long, device="cuda"), 10).double()
    perm = permutations(s)
    held = [torch.as_tensor(inputs(valid, p), device="cuda", dtype=torch.float64) for p in perm]
    history = Matched("multi", views(w))
    memories = []
    with Path("outputs/09/stages.csv").open() as f:
        saved = {int(r["after"]): float(r["cost"]) for r in csv.DictReader(f)
                 if r["method"] == "multi" and int(r["seed"]) == s}
    states, choices, items, boundaries = [], [], [], []
    for t, p in enumerate(perm):
        current = torch.as_tensor(inputs(X, p), device="cuda")
        rng = np.random.default_rng([s, t, 501])
        order = np.stack([rng.permutation(len(y)) for _ in range(5)]).reshape(5, -1, 5, 10)
        if t:
            project = Filter(history, views(w))
            for epoch, batches in enumerate(order):
                info, decisions, candidates = probe(memories, w, current, labels, held, vy,
                                                     (s, t, epoch))
                states.append(info)
                choices.extend(decisions)
                items.extend(candidates)
                fit(current, labels, w, torch.as_tensor(batches, device="cuda"), None, project)
        samples = None
        if t < 9:
            idx = torch.as_tensor(rng.choice(len(y), 300, replace=False), device="cuda")
            samples = current.index_select(0, idx)
            memories.append(Memory(w.double(), samples.double(), labels[idx].double()))
        cost = history.append(views(w), samples)
        full = sum(float(m.absolute(w.double())[0]) for m in memories)
        if abs(cost-full) > 1e-8:
            raise ArithmeticError(("history mismatch", cost, full))
        boundaries.append(dict(seed=s, task=t+1, cost=cost, reference_cost=saved[t+1],
                               cost_difference=cost-saved[t+1], direct_error=abs(cost-full)))
        print("stage", s, t+1, len(states), len(items), "difference", cost-saved[t+1],
              "seconds", round(perf_counter()-start, 2), "bytes", storage_guard(), flush=True)
    payload = dict(states=states, choices=choices, items=items, boundaries=boundaries)
    tmp = DEST/f"{s}.part"
    write_json(tmp, payload)
    tmp.replace(DEST/f"{s}.json")


@torch.no_grad()
def check():
    """Check the logit curvature factors independently on artificial inputs."""
    rng = torch.Generator(device="cuda").manual_seed(11819)
    def draw(n, d):
        return torch.randn(n, d, device="cuda", dtype=torch.float64, generator=rng)
    w = draw(1, 89400)[0]*.055
    X = draw(16, 784)
    y = torch.eye(10, device="cuda", dtype=w.dtype)[torch.arange(16, device="cuda") % 10]
    memory = Memory(w, X, y)
    a, b, c = views(w)
    with torch.enable_grad():
        first = (X @ a.T).requires_grad_()
        second = first.relu() @ b.T
        logits = second.relu() @ c.T
        probability = logits.softmax(-1)
        derivatives = [torch.autograd.grad(v.sum(), (first, second, logits), retain_graph=True)
                       for v in logits.unbind(-1)]
    H = torch.diag_embed(probability) - probability[:, :, None]*probability[:, None, :]
    for k, (_, _, R, _) in enumerate(memory.blocks):
        J = torch.stack([d[k] for d in derivatives], 1)
        ref = (J.transpose(1, 2) @ H @ J).mean(0)
        torch.testing.assert_close(R, ref, atol=1e-11, rtol=1e-9)
    point = w+.001*draw(1, len(w))[0]
    models, picks, scores, actual, _, info = decide([memory], point, X, y, (0, 1, 0))
    if len(picks) != 6 or len(models) != len(actual):
        raise ArithmeticError("decision shape mismatch")
    print("checks passed", info["gain_error"], info["norm_error"], flush=True)


@torch.no_grad()
def main():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("select a single CUDA device")
    device = torch.cuda.get_device_properties(0)
    requested = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if requested.startswith("GPU-") and str(device.uuid).removeprefix("GPU-") != requested[4:]:
        raise RuntimeError("device mismatch")
    torch.set_float32_matmul_precision("highest")
    DEST.mkdir(exist_ok=True, parents=True)
    print("start", storage_guard(), flush=True)
    check()
    with np.load(CACHE, allow_pickle=False) as data:
        X = (data["x_train"].reshape(60000, 784).astype(np.float32)/255.-.1307)/.3081
        y = data["y_train"]
    for seed in SEEDS:
        if (DEST/f"{seed}.json").exists():
            print("retained", seed, flush=True)
            continue
        train(seed, X[6000:], y[6000:], X[:6000], y[:6000])
    report()
    print("done", storage_guard(), torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
