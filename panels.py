"""Study 15. Estimates on fixed subsamples and the sources of predictive cost error."""
import csv
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn.functional import one_hot

from blocks import BLOCKS, Schedule, action, evaluate, finite_step
from engine import OUT, SEEDS, fit, storage_guard, views
from paths import add_kl, correct, previous, solve
from phases import batches
from run import write_csv, write_json
from sample import Memory, gradient, predict
from train import initialize, inputs, permutations
from theo_cl.data import CACHE
from theo_cl.factors import Matched

DEST = Path("outputs/15")
ARMS = ("shared", "pair", "guard", "other")


def solve_many(gram, offset, radius):
    """Refine a numerical support estimate and certify against every constraint."""
    if len(gram) <= 9:
        return solve(gram, offset, radius)
    scale = np.sqrt(np.max(np.diag(gram)))
    if not np.isfinite(gram).all() or not np.isfinite(offset).all() or radius <= 0:
        raise ArithmeticError("invalid problem")
    if scale <= 1e-12:
        return np.eye(len(offset))[offset.argmax()], None
    G = (gram+gram.T)/(2*scale**2)
    h = (offset-offset.max())/(radius*scale)
    indices = np.flatnonzero(h >= -2.-1e-12)
    A = G[np.ix_(indices, indices)]
    b = h[indices]
    n = len(b)

    def certificate(q):
        p = np.zeros(len(h))
        p[indices] = np.maximum(q, 0.)
        if p.sum() <= 0 or not np.isfinite(p).all():
            return None
        p /= p.sum()
        if abs(p.sum()-1) > 1e-12 or p.min() < 0:
            return None
        gp = G @ p
        norm = np.sqrt(max(0., float(p @ gp)))
        if norm*scale <= 1e-12:
            return None
        gap = float(np.max(h-gp/norm)-(p @ h-norm))
        return (p, gap) if abs(gap) <= 1e-7 else None

    def dual(q):
        aq = A @ q
        norm = np.sqrt(max(1e-28, float(q @ aq)))
        return norm-b @ q, aq/norm-b

    top = np.eye(n)[np.argmax(b)]
    result = certificate(top)
    if result is not None:
        return result
    for init in (np.ones(n)/n, top):
        opt = minimize(dual, init, jac=True, method="SLSQP", bounds=[(0., 1.)]*n,
                       constraints=[dict(type="eq", fun=lambda x: x.sum()-1,
                                         jac=lambda x: np.ones_like(x))],
                       options={"ftol": 1e-13, "maxiter": 100})
        # Solve on the candidate face analytically. No reliance on solver status.
        for cutoff in (1e-9, 1e-6, 1e-12):
            ids = np.flatnonzero(opt.x > cutoff)
            if len(ids)==0:
                continue
            y = b[ids]
            try:
                rb, r1 = np.linalg.solve(A[np.ix_(ids, ids)], np.stack((y, np.ones_like(y)), 1)).T
            except np.linalg.LinAlgError:
                continue
            den = r1.sum()
            if den <= 0:
                continue
            center = rb.sum()/den
            u = rb-center*r1
            room = 1-(y-center) @ u
            if room <= 0:
                continue
            q = np.zeros(n)
            q[ids] = u+np.sqrt(room/den)*r1
            result = certificate(q)
            if result is not None:
                return result
        result = certificate(opt.x)
        if result is not None:
            return result
    # Rare fallback to the exact face enumeration of study 14.
    return solve(gram, offset, radius)


def adjusted(w, X, y, memories, arm, row):
    """Each pair of successive records belongs to one task and shares its anchor."""
    if arm in ("shared", "other"):
        return correct(w, X, y, memories, "total", row)
    point = w.double()
    g = gradient(point, X, y)
    norm = float(g.norm())
    if not np.isfinite(norm):
        raise ArithmeticError("invalid gradient")
    r = min(.03, .01*norm)
    row.update(radius=r, high=None, top=None, weight_max=None, active=None, gap=None,
               step=None, train_change=None, mean_q=None, max_q=None, total_q=None)
    if norm <= 1e-12:
        return "stationary"
    u = -g/norm
    z = torch.stack([point-m.anchor for m in memories])
    B = torch.stack([action(m, v) for m, v in zip(memories, z)])
    if arm == "pair":
        B = .5*(B[::2]+B[1::2])
        z = z[::2]
    cost = .5*(B*z).sum(1)
    if not torch.isfinite(cost).all():
        raise ArithmeticError("nonfinite cost")
    row.update(high=float(cost.max()), top=int(cost.argmax())+1)
    V = B-(B @ u)[:, None]*u
    p, gap = solve_many((V @ V.T).cpu().numpy(), cost.cpu().numpy(), r)
    row.update(gap=gap, weight_max=float(p.max()), active=int((p>1e-8).sum()))
    d = V.new_tensor(p) @ V
    length = float(d.norm())
    if not np.isfinite(length):
        raise ArithmeticError("invalid direction")
    if length <= 1e-12:
        return "zero"
    if gap is None:
        raise ArithmeticError("missing certificate")
    result = finite_step(point, X, y, u, -d/length, r)
    if result is None:
        return "bracket"
    candidate, error = result
    delta = candidate.double()-point
    quad = .5*torch.stack([delta.dot(action(m, delta)) for m in memories])
    if arm=="pair":
        quad = .5*(quad[::2]+quad[1::2])
    q = B @ delta + quad
    if not torch.isfinite(q).all():
        raise ArithmeticError("invalid changes")
    row.update(step=float(delta.norm()), train_change=error, mean_q=float(q.mean()),
               max_q=float(q.max()), total_q=float((cost+q).max()-cost.max()))
    if abs(error) > 1e-6:
        return "mismatch"
    if row["total_q"] >= 0:
        return "proxy"
    w.copy_(candidate)
    return "accept"


def groups(seed, t, size):
    order, rng = batches(seed, t, size)
    a = rng.choice(size, 300, replace=False)
    rest = np.setdiff1d(np.arange(size), a)
    b, c = np.random.default_rng([seed, t, 1501]).choice(rest, 600, replace=False).reshape(2, 300)
    return order, (a, b, c)


def factors(w, x):
    # Use the model distribution at the anchor. No old class labels are needed.
    point = w.double()
    features = x.double()
    target = predict(point, features)[0].softmax(-1)
    m = Memory(point, features, target)
    m.blocks = [(S, e, R, None) for S, e, R, _ in m.blocks]
    return m


def value(m, w):
    z = w.double()-m.anchor
    return .5*float(z.dot(action(m, z)))


def aggregate(arm, a, b, left, right):
    return {"shared": a, "other": b, "pair": .5*(left+right), "guard": max(left, right)}[arm]


def train(seed, arm, X, y, first):
    labels = one_hot(torch.as_tensor(y, dtype=torch.long, device="cuda"), 10).float()
    w = torch.as_tensor(first, device="cuda").clone()
    maps = Matched("ridge", views(w))
    snapshots = [np.concatenate([v.ravel() for v in initialize(seed)])]
    memories, events, stages, costs = [], [], [], {}
    two = arm in ("pair", "guard")
    fields = ("radius", "high", "top", "weight_max", "active", "gap", "step",
              "train_change", "mean_q", "max_q", "total_q")
    for t, p in enumerate(permutations(seed)):
        start = perf_counter()
        current = torch.as_tensor(inputs(X, p), device="cuda")
        order, (a, b, _) = groups(seed, t, len(y))
        begin = len(events)

        def finish(block, idx):
            r = {}
            status = adjusted(w, current.index_select(0, idx).double(),
                              labels.index_select(0, idx).double(), memories, arm, r)
            events.append(dict(seed=seed, arm=arm, task=t+1, block=block, status=status,
                               **{k: r[k] for k in fields}))

        if t:
            schedule = Schedule(torch.as_tensor(order, device="cuda"), finish)
            fit(current, labels, w, schedule, None, None, filters=maps.maps)
        snapshots.append(w.cpu().numpy().copy())
        for j in range(t):
            if two:
                left, right = (value(m, w) for m in memories[2*j:2*j+2])
                cost = aggregate(arm, 0., 0., left, right)
            else:
                cost = value(memories[j], w)
            costs[t+1, j+1] = cost
        costs[t+1, t+1] = 0.
        if t<9:
            samples = current.index_select(0, torch.as_tensor(a, device="cuda"))
            maps.append(views(w), samples)
            if two:
                memories.extend(factors(w, x) for x in samples.split(150))
            else:
                if arm=="other":
                    samples = current.index_select(0, torch.as_tensor(b, device="cuda"))
                memories.append(factors(w, samples))
            del samples
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        count = len(events)-begin
        if count != (BLOCKS if t else 0):
            raise ArithmeticError("incomplete stage")
        accepted = sum(r["status"]=="accept" for r in events[begin:])
        stages.append(dict(seed=seed, arm=arm, after=t+1, blocks=count,
                           accepted=accepted, seconds=seconds))
        print("stage", seed, ARMS.index(arm), t+1, count, accepted,
              round(seconds, 2), storage_guard(), flush=True)
        del current
    return np.stack(snapshots), events, stages, costs


def components(anchor, current, x):
    """KL at the realized endpoint and directional GGN with and without cross-layer terms."""
    A, B, C = views(anchor)
    dA, dB, dC = views(current-anchor)
    h1 = (x @ A.T).relu()
    h2 = (h1 @ B.T).relu()
    logp = (h2 @ C.T).log_softmax(-1)
    p = logp.exp()
    logq = predict(current, x)[0].log_softmax(-1)
    kl = (p*(logp-logq)).sum(1).mean()
    j1 = ((((x @ dA.T)*(h1>0)) @ B.T)*(h2>0)) @ C.T
    j2 = ((h1 @ dB.T)*(h2>0)) @ C.T
    j3 = h2 @ dC.T

    def quad(v):
        center = (p*v).sum(1, keepdim=True)
        return .5*(p*(v-center).square()).sum(1).mean()

    return float(kl), float(quad(j1+j2+j3)), float(quad(j1)+quad(j2)+quad(j3))


TERMS = ("held_minus_unused", "unused_minus_used", "finite", "cross", "factor", "aggregation")


def diagnose(seed, arm, snapshots, X, trajectory):
    rows = []
    recorded = {(r["after"], r["task"]): r for r in trajectory if r["arm"]==arm}
    points = torch.as_tensor(snapshots, dtype=torch.float64, device="cuda")
    for j, p in enumerate(permutations(seed)[:-1], start=1):
        _, ids = groups(seed, j-1, len(X))
        data = [torch.as_tensor(inputs(X[idx], p), device="cuda", dtype=torch.float64)
                for idx in ids]
        anchor = points[j]
        records = [factors(anchor, x) for x in [data[0], data[1], *data[0].split(150)]]
        for t in range(j+1, 11):
            ref, current = recorded[t, j], points[t]
            a, b, left, right = [value(m, current) for m in records]
            q = aggregate(arm, a, b, left, right)
            if abs(q-ref["proxy"]) > 1e-8:
                raise ArithmeticError("boundary mismatch")
            stats = [components(anchor, current, x) for x in data]
            kl, full, diag = stats[int(arm=="other")]
            ka, kb, kc = [s[0] for s in stats]
            qm = b if arm=="other" else a
            kv = ref["held_kl"]
            parts = (kv-kc, kc-kl, kl-full, full-diag, diag-qm, qm-q)
            error = kv-q-sum(parts)
            if abs(error)>1e-8 or not np.isfinite([*parts, q, left, right, a, b, ka, kb, kc]).all():
                raise ArithmeticError("invalid decomposition")
            rows.append(dict(seed=seed, arm=arm, task=j, after=t, change=ref["change"],
                             held_kl=kv, kl_a=ka, kl_b=kb, kl_c=kc, q_a=a, q_b=b,
                             q_left=left, q_right=right, proxy=q, full_ggn=full,
                             within_ggn=diag, error=error, **dict(zip(TERMS, parts))))
    return rows


def reference(seed, events, trajectory):
    prior = previous("14")

    def earlier(name, keys):
        with (prior/(name+".csv")).open() as f:
            return {tuple(int(r[k]) for k in keys): r for r in csv.DictReader(f)
                    if int(r["seed"])==seed and r["arm"]=="total"}

    errors, diffs, count = [], [], 0
    fields = ("task", "block")
    ref = earlier("blocks", fields)
    for r in events:
        if r["arm"]!="shared":
            continue
        before = ref[r["task"], r["block"]]
        count += int(r["status"]!=before["status"])
        errors.append(max(abs(r[k]-float(before[k])) for k in ("radius", "high", "step",
                          "train_change", "mean_q", "max_q", "total_q") if r[k] is not None))
    ref = earlier("trajectory", ("after", "task"))
    for r in trajectory:
        if r["arm"]=="shared":
            before = ref[r["after"], r["task"]]
            diffs.append(max(abs(r[k]-float(before[k])) for k in
                             ("accuracy_pct", "loss", "change", "held_kl", "proxy", "pre_pct", "pre_loss")))
    assert len(errors)==2430 and len(diffs)==55
    print("reference", seed, count, max(errors), max(diffs), flush=True)
    return dict(seed=seed, mismatches=count, block_error=max(errors), boundary_error=max(diffs))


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
    print("locked", seed, len(events), len(stages), flush=True)
    trajectory, scores = evaluate(seed, models, X[:6000], y[:6000])
    add_kl(seed, models, X[:6000], trajectory, history)
    contributions = []
    for row in scores:
        arm = row["arm"]
        group = [s for s in stages if s["arm"]==arm]
        row.update(seconds=sum(s["seconds"] for s in group),
                   accepted=sum(s["accepted"] for s in group))
        contributions.extend(diagnose(seed, arm, models[arm], X[6000:], trajectory))
    check = reference(seed, events, trajectory)
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  checks=[check], components=contributions)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, result)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=29160, stages=120, trajectory=660, seeds=12, checks=3, components=540)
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
    for number, arm in (("12", "base"), ("14", "mean")):
        with (previous(number)/"seeds.csv").open() as f:
            for r in csv.DictReader(f):
                if r["arm"]==arm:
                    scores[int(r["seed"]), arm] = {k: float(r[k]) for k in
                                                  ("worst_damage", "mean_damage", "final_pct")}
    results = {}
    for left, right in ([("guard", "pair"), ("pair", "shared"), ("guard", "shared"),
                         ("other", "shared")]+[(a, b) for a in ARMS[:3] for b in ("base", "mean")]):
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
