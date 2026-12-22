"""Study 18. Equal-loss steps with a restricted second-order model."""
import csv
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from blocks import BLOCKS, Schedule, action, evaluate, finite_step
from engine import OUT, SEEDS, fit, storage_guard, views
from panels import factors, groups
from paths import add_kl, correct, previous
from run import write_csv, write_json
from sample import gradient, loss, predict
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/18")
ARMS = ("cap", "ray", "plane", "curved", "small")
SITES = (1, 68, 135, 203, 270)
TOL = 1e-8


def trust(b, K, r):
    """Global solution on a ball of dimension one or two, including singular cases."""
    if not np.isfinite(b).all() or not np.isfinite(K).all() or not 0<r<=.03:
        raise ArithmeticError("invalid subproblem")
    scale = max(np.linalg.norm(b), r*np.linalg.norm(K), 1e-12)
    a, A = b/scale, (K+K.T)*(.5*r/scale)
    eig, basis = np.linalg.eigh(A)
    c = basis.T @ a
    lower = max(0., -float(eig[0]))
    shifted = eig+lower
    free = shifted<=1e-13
    z = np.divide(-c, shifted, where=~free, out=np.zeros_like(c))
    hard = False
    if np.linalg.norm(c[free])<=1e-13 and np.linalg.norm(z)<=1.:
        lam = lower
        if lower>0:
            hard = True
            z[0] = np.copysign(np.sqrt(max(0., 1.-z@z)), -c[0])
    else:
        lo, hi = 0., 2.
        for _ in range(90):
            mid = .5*(lo+hi)
            z = -c/(shifted+mid)
            norm2 = z @ z
            if abs(norm2-1.)<=1e-13:
                break
            if norm2>1.:
                lo = mid
            else:
                hi = mid
        lam = lower+mid
    p = basis @ z
    size = float(np.linalg.norm(p))
    residual = max(0., size-1., -(eig[0]+lam), -lam, abs(lam*(1.-size)),
                   np.linalg.norm(A@p+a+lam*p))
    pred = float(scale*r*(a@p+.5*p@A@p))
    if not np.isfinite([size, residual, pred]).all() or residual>TOL or pred>1e-12:
        raise ArithmeticError("uncertified restricted solution")
    two = len(a)==2
    info = dict(dim=len(a), scale=float(scale), a1=float(a[0]), a2=float(a[1]) if two else 0.,
                A11=float(A[0,0]), A12=float(A[0,1]) if two else 0.,
                A22=float(A[1,1]) if two else 0., p1=float(p[0]), p2=float(p[1]) if two else 0.,
                multiplier=float(lam), minimum=float(eig[0]), hard=int(hard),
                residual=float(residual), predicted=pred)
    return r*p, info


def projected_loss(point, X, y, U):
    with torch.enable_grad():
        x = point.detach().requires_grad_(True)
        g, = torch.autograd.grad(loss(x, X, y)[0], x, create_graph=True)
        columns = [torch.autograd.grad(g.dot(v), x, retain_graph=i+1<len(U))[0]
                   for i,v in enumerate(U)]
        mat = torch.stack(columns) @ U.T
    return .5*(mat+mat.T)


def restricted(memories, point, X, y, u, average, first, norm, rule):
    def apply(v):
        return torch.stack([action(m, v) for m in memories]).mean(0)

    directions = [first]
    if rule=="cap":
        return first[None], first.new_zeros((1,1)), 0.
    actions = [apply(first)]
    if rule!="ray":
        q = actions[0].clone()
        for _ in range(2):
            q = q-u.dot(q)*u-first.dot(q)*first
        if q.norm()>1e-12:
            q = q/q.norm()
            directions.append(q)
            actions.append(apply(q))
    U = torch.stack(directions)
    K = torch.stack(actions) @ U.T
    K = .5*(K+K.T)
    bend = 0.
    if rule in ("curved", "small"):
        correction = (average.dot(u)/norm)*projected_loss(point, X, y, U)
        K = K+correction
        bend = float(correction.norm())
    return U, K, bend


def propose(w, X, y, memories, rule, key):
    """Compute a candidate without mutating the endpoint. Rejections return the endpoint."""
    point = w.double()
    g = gradient(point, X, y)
    norm = float(g.norm())
    if not np.isfinite(norm):
        raise ArithmeticError("invalid current gradient")
    r = min(.03, .01*norm) if rule=="small" else .03
    row = dict(**key, arm=rule, radius=r, grad_norm=norm, status="stationary")
    attrs = ("before_avg before_max step train_change mean_q max_q total_q dim scale a1 a2 "
             "A11 A12 A22 p1 p2 multiplier minimum hard residual predicted orthogonal bend "
             "length cosine check_error")
    row.update(dict.fromkeys(attrs.split()))
    if norm<=1e-12:
        return w, row
    u = -g/norm
    z = torch.stack([point-m.anchor for m in memories])
    slopes = torch.stack([action(m,v) for m,v in zip(memories,z)])
    costs = .5*(slopes*z).sum(1)
    if not torch.isfinite(costs).all():
        raise ArithmeticError("nonfinite old cost")
    row.update(before_avg=float(costs.mean()), before_max=float(costs.max()))
    average = slopes.mean(0)
    tangent = (slopes-(slopes@u)[:,None]*u).mean(0)
    if tangent.norm()<=1e-12:
        row["status"] = "zero"
        return w,row
    U,K,bend = restricted(memories, point, X, y, u, average, -tangent/tangent.norm(), norm, rule)
    basis = torch.cat([u[None],U])
    identity = torch.eye(len(basis), dtype=point.dtype, device=point.device)
    error = float((basis@basis.T-identity).abs().max())
    if not np.isfinite([error,bend]).all() or error>TOL:
        raise ArithmeticError("nonorthogonal basis")
    coords, info = trust((U@average).cpu().numpy(), K.cpu().numpy(), r)
    length = float(np.linalg.norm(coords))
    row.update(**info, orthogonal=error, bend=bend, length=length)
    if length<=1e-12:
        row["status"] = "zero"
        return w,row
    v = point.new_tensor(coords/length) @ U
    row["cosine"] = float(coords[0]/length)
    res = finite_step(point, X, y, u, v, length)
    if res is None:
        row["status"] = "bracket"
        return w,row
    candidate, train_change = res
    d = candidate.double()-point
    products = torch.stack([action(m,d) for m in memories])
    change = (slopes+.5*products) @ d
    after = costs+change
    direct = .5*((slopes+products)*(z+d)).sum(1)
    gap = float((after-direct).abs().max())
    if not torch.isfinite(after).all() or not np.isfinite(gap) or gap>TOL:
        raise ArithmeticError("old-cost mismatch")
    row.update(step=float(d.norm()), train_change=train_change, mean_q=float(change.mean()),
               max_q=float(change.max()), total_q=float(after.max()-costs.max()), check_error=gap)
    if abs(train_change)>1e-6:
        row["status"] = "mismatch"
    elif row["mean_q"]>=0:
        row["status"] = "proxy"
    else:
        row["status"] = "accept"
        return candidate,row
    return w,row


def alternatives(w, X, y, memories, key, chosen, record):
    """Branch only at preselected states. Keep parameters in memory for offline evaluation."""
    weights, events = [w.cpu().numpy().copy()], []
    for name in ARMS+("mean",):
        if name=="curved":
            proposal, r = chosen, record
        elif name=="mean":
            proposal, r = w.clone(), {}
            r["status"] = correct(proposal, X, y, memories, "mean", r)
        else:
            proposal, r = propose(w, X, y, memories, name, key)
        ok = r["status"]=="accept"
        events.append(dict(**key, arm=name, status=r["status"],
                           step=r["step"] if ok else 0., train_change=r["train_change"] if ok else 0.,
                           mean_q=r["mean_q"] if ok else 0., proposed_q=r["mean_q"]))
        weights.append(proposal.cpu().numpy().copy())
    return np.stack(weights), events


def train(seed, arm, X, y, first):
    labels = one_hot(torch.as_tensor(y, dtype=torch.long, device="cuda"), 10).float()
    w = torch.as_tensor(first, device="cuda").clone()
    history = Matched("ridge", views(w))
    snapshots = [np.concatenate([v.ravel() for v in initialize(seed)])]
    memories, events, stages, costs, sites = [], [], [], {}, []
    for t, p in enumerate(permutations(seed)):
        start = perf_counter()
        current = torch.as_tensor(inputs(X, p), device="cuda")
        order, ids = groups(seed, t, len(y))
        begin = len(events)
        extra = 0.

        def finish(block, idx):
            nonlocal extra
            key = dict(seed=seed, task=t+1, block=block)
            bx = current.index_select(0, idx).double()
            by = labels.index_select(0, idx).double()
            candidate, row = propose(w, bx, by, memories, arm, key)
            audit = arm=="curved" and block in SITES
            if audit:
                torch.cuda.synchronize()
                tic = perf_counter()
                sites.append(alternatives(w, bx, by, memories, key, candidate, row))
            w.copy_(candidate)
            if audit:
                if not np.array_equal(w.cpu().numpy(), sites[-1][0][ARMS.index(arm)+1]):
                    raise ArithmeticError("committed point differs from branch")
                extra += perf_counter()-tic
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
            history.append(views(w), samples)
            memories.append(factors(w, samples))
            del samples
        torch.cuda.synchronize()
        seconds = perf_counter()-start-extra
        count = len(events)-begin
        if count != (BLOCKS if t else 0):
            raise ArithmeticError("unexpected schedule")
        accepted = sum(r["status"]=="accept" for r in events[begin:])
        stages.append(dict(seed=seed, arm=arm, after=t+1, blocks=count,
                           accepted=accepted, seconds=seconds, branch_seconds=extra))
        print("stage", seed, ARMS.index(arm), t+1, count, accepted,
              round(seconds, 2), storage_guard(), flush=True)
        del current
    return np.stack(snapshots), events, stages, costs, sites


def evaluate_sites(seed, snapshots, sites, X, y):
    device = "cuda"
    points = torch.as_tensor(snapshots, dtype=torch.float64, device=device)
    labels = one_hot(torch.as_tensor(y, dtype=torch.long, device=device), 10).double()
    tasks, proposals = [], []
    # Each task reuses a single permutation and anchor across all applicable states.
    for j,p in enumerate(permutations(seed), 1):
        x = torch.as_tensor(inputs(X, p), dtype=torch.float64, device=device)
        teacher = predict(points[j],x)[0].log_softmax(-1)
        for weights, events in sites:
            t = events[0]["task"]
            if j>t:
                continue
            ws = torch.as_tensor(weights, dtype=torch.float64, device=device)
            lp = predict(ws,x).log_softmax(-1)
            change = lp[0]-lp[1:]
            ce = (change*labels).sum(2).mean(1).tolist()
            if j==t:
                for event,v in zip(events,ce):
                    event["current_change"] = v
                continue
            kl = (change*teacher.exp()).sum(2).mean(1).tolist()
            for event,v,k in zip(events,ce,kl):
                row = {name:event[name] for name in ("seed","arm","task","block")}
                tasks.append(dict(**row, old_task=j, loss_change=v, kl_change=k))
                event["old_change"] = event.get("old_change",0.)+v/(t-1)
                event["kl_change"] = event.get("kl_change",0.)+k/(t-1)
    for weights,events in sites:
        for e in events:
            if e["status"]!="accept" and max(abs(e[k]) for k in
                    ("current_change","old_change","kl_change"))>TOL:
                raise ArithmeticError("rejected point changed")
            proposals.append(e)
    return proposals, tasks


@torch.no_grad()
def run_seed(seed, X, y):
    with np.load(OUT/f"{seed}.npz", allow_pickle=False) as file:
        first = np.concatenate([file[f"arr_{i}"].ravel() for i in range(3)])
    if first.dtype != np.float32 or first.shape != (89400,):
        raise ValueError("unexpected anchor")
    models, history, events, stages, sites = {}, {}, [], [], []
    for arm in ARMS:
        path, batch, boundaries, costs, probes = train(seed, arm, X[6000:], y[6000:], first)
        models[arm], history[arm] = path, costs
        events.extend(batch)
        stages.extend(boundaries)
        sites.extend(probes)
    if len(sites)!=9*len(SITES):
        raise ArithmeticError("missing common states")
    print("locked", seed, len(events), len(stages), len(sites), flush=True)
    trajectory, scores = evaluate(seed, models, X[:6000], y[:6000])
    add_kl(seed, models, X[:6000], trajectory, history)
    for row in scores:
        group = [s for s in stages if s["arm"]==row["arm"]]
        row.update(seconds=sum(s["seconds"] for s in group),
                   accepted=sum(s["accepted"] for s in group))
    proposals, tasks = evaluate_sites(seed, models["curved"], sites, X[:6000], y[:6000])
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  branches=proposals, details=tasks)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, result)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=36450, stages=150, trajectory=825, seeds=15, branches=810, details=4050)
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
    pairs += [("curved","cap"), ("ray","cap"), ("plane","ray"),
              ("curved","plane"), ("curved","small")]
    for left, right in pairs:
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
