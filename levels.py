"""Study 19. Invert the retention versus displacement curve in nested tangent spaces."""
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
from paths import add_kl, previous
from ranges import SITES, evaluate_sites, trust
from run import write_csv, write_json
from sample import gradient
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/19")
ARMS = ("fixed2", "fixed4", "target", "free4")
CHOICES = ("ray","fixed2","plane","fixed4","target","free4")
RADIUS = .03
TOL = 1e-8


class Model:
    """A restricted quadratic. Keep physical units outside the trust-region solver."""

    def __init__(self, b, K):
        self.b = b
        self.K = .5*(K+K.T)
        self.eig, self.basis = np.linalg.eigh(self.K)
        self.c = self.basis.T @ self.b
        if self.eig[0]<-TOL or not np.isfinite(self.c).all():
            raise ArithmeticError("invalid historical form")
        self.free = self.ball(RADIUS)
        self.length = min(float(np.linalg.norm(self.free[0])), RADIUS)
        self.gain = self.decrease(self.free[0])
        if self.gain<=0 or self.length<=0:
            raise ArithmeticError("nonpositive reference")

    def decrease(self, d):
        return -float((self.b+.5*(self.K@d))@d)

    def ball(self, radius, shift=0.):
        d, info = trust(self.b, self.K-shift*np.eye(len(self.b)), radius)
        return d, info["multiplier"]*info["scale"]/radius-shift

    def sphere(self, radius):
        # A scalar Hessian shift is constant on a fixed sphere.
        x, lam = self.ball(radius)
        if abs(np.linalg.norm(x)-radius)>1e-12:
            shift = self.eig[-1]+max(1e-9,np.linalg.norm(self.b)/radius)
            x, lam = self.ball(radius, shift)
        return x, lam

    def inverse(self, target):
        """Shortest displacement with at least the specified model decrease."""
        if target<=0 or target>self.gain+1e-12:
            raise ArithmeticError("infeasible target")
        if self.gain-target<=max(1e-16,1e-12*target):
            return self.free
        lo = max(self.free[1],0.)
        hi = max(2.*float(self.c@self.c)/target, 2.*lo, 1e-12)
        for _ in range(80):
            lam = .5*(lo+hi)
            z = -self.c/(self.eig+lam)
            value = -float(z@(self.c+.5*self.eig*z))
            if abs(value-target)<=1e-13*target:
                break
            if value>target:
                lo = lam
            else:
                hi = lam
        return self.basis@z, lam

    def certify(self, x, lam, mode, reference):
        length = float(np.linalg.norm(x))
        scale = max(np.linalg.norm(self.b),length*np.linalg.norm(self.K),1e-12)
        value = self.decrease(x)
        z = self.basis.T@x
        gap = max(np.linalg.norm(self.c+(self.eig+lam)*z)/scale,
                  -(self.eig[0]+lam)*length/scale,
                  max(0.,length/RADIUS-1.))
        mismatch = 0.
        if mode=="fixed":
            mismatch = abs(length-reference)
        else:
            gap = max(gap, -lam*length/scale)
            if mode=="target":
                mismatch = abs(value-reference)
            else:
                gap = max(gap,abs(lam*(RADIUS-length))/scale)
        if not np.isfinite([gap, mismatch, value]).all() or max(gap,mismatch)>TOL:
            raise ArithmeticError("invalid restricted certificate")
        info = dict(dim=len(x), scale=float(scale), multiplier=float(lam), length=length,
                    gain=value, residual=float(gap), match_error=float(mismatch))
        for name, arr in (("eig",self.eig),("lin",self.c),("coord",z)):
            for i in range(4):
                info[name+str(i+1)] = float(arr[i]) if i<len(x) else None
        return info


def build(point, u, memories, n):
    offsets = torch.stack([point-m.anchor for m in memories])
    slopes = torch.stack([action(m,z) for m,z in zip(memories,offsets)])
    costs = .5*(slopes*offsets).sum(1)
    h = slopes.mean(0)
    q = -(slopes-(slopes@u)[:,None]*u).mean(0)
    vectors, products = [], []
    for j in range(n):
        if j:
            for _ in range(2):
                q = q-u.dot(q)*u
                for v in vectors:
                    q = q-v.dot(q)*v
        size = q.norm()
        if not torch.isfinite(size):
            raise ArithmeticError("invalid direction")
        if size<=1e-12:
            break
        v = q/size
        vectors.append(v)
        q = torch.stack([action(m,v) for m in memories]).mean(0)
        products.append(q)
    if not vectors:
        return None
    U, H = torch.stack(vectors), torch.stack(products)
    basis = torch.cat([u[None],U])
    I = torch.eye(len(basis),device=point.device,dtype=point.dtype)
    orthogonal = float((basis@basis.T-I).abs().max())
    if not np.isfinite(orthogonal) or orthogonal>TOL:
        raise ArithmeticError("basis check")
    b, K = (U@h).cpu().numpy(), (H@U.T).cpu().numpy()
    models = {k: Model(b[:k], K[:k,:k]) for k in (1,2,4) if k<=n}
    if models[1].gain>models[2].gain+TOL or (n==4 and models[2].gain>models[4].gain+TOL):
        raise ArithmeticError("nonnested gains")
    return offsets,slopes,costs,h,U,H,models,orthogonal


def solution(models, rule):
    if rule in ("ray","plane","free4"):
        m = models[{"ray":1, "plane":2, "free4":4}[rule]]
        x, lam = m.free
        mode, ref = "ball", RADIUS
    elif rule in ("fixed2","fixed4"):
        k = 2 if rule=="fixed2" else 4
        m, previous_model = models[k], models[k//2]
        mode,ref = "fixed",previous_model.length
        x,lam = m.sphere(ref)
        if m.decrease(x)<previous_model.gain-TOL:
            raise ArithmeticError("worse fixed-length objective")
    elif rule=="target":
        m = models[4]
        mode,ref = "target",models[2].gain
        x,lam = m.inverse(ref)
        if np.linalg.norm(x)>models[2].length+TOL:
            raise ArithmeticError("longer than feasible predecessor")
    else:
        raise ValueError(rule)
    return x,m.certify(x,lam,mode,ref)


def empty(key, rule):
    row = dict(**key, arm=rule, status="stationary")
    stats = ("dim scale multiplier length gain residual match_error orthogonal before_avg "
             "before_max grad_norm cosine bound slope_norm slope_dot step train_change "
             "mean_q max_q total_q direct_error model_error").split()
    stats += [stem+str(i) for stem in ("eig","lin","coord") for i in range(1,5)]
    stats += [stem+str(i) for stem in ("radius","gain") for i in (1,2,4)]
    row.update(dict.fromkeys(stats))
    return row


def candidate(w, point, X, y, memories, u, norm, state, rule, key):
    row = empty(key,rule)
    row.update(grad_norm=norm)
    if state is None:
        if norm>1e-12:
            row["status"] = "zero"
        return w,row
    offsets,slopes,costs,h,U,H,models,orthogonal = state
    x,info = solution(models,rule)
    row.update(**info, orthogonal=orthogonal, before_avg=float(costs.mean()),
               before_max=float(costs.max()))
    for k,m in models.items():
        row["radius"+str(k)] = m.length
        row["gain"+str(k)] = m.gain
    length = row["length"]
    if length<=1e-12:
        row["status"] = "zero"
        return w,row
    coeff = point.new_tensor(x)
    d = coeff @ U[:len(x)]
    Hd = coeff @ H[:len(x)]
    projection = h+Hd
    projection = projection-u.dot(projection)*u
    slope_dot, slope_norm = float(projection.dot(d)), float(projection.norm())
    bound = slope_dot+length*slope_norm
    model_error = abs(float((h+.5*Hd).dot(d))+row["gain"])
    if not np.isfinite([model_error,bound]).all() or bound < -TOL or model_error>TOL:
        raise ArithmeticError("full-space model check")
    row.update(bound=bound, slope_norm=slope_norm, slope_dot=slope_dot,
               model_error=model_error, cosine=float(x[0]/length))
    res = finite_step(point,X,y,u,d/length,length)
    if res is None:
        row["status"] = "bracket"
        return w,row
    proposal, error = res
    delta = proposal.double()-point
    products = torch.stack([action(m,delta) for m in memories])
    change = (slopes+.5*products)@delta
    after = costs+change
    actual = .5*((offsets+delta)*(slopes+products)).sum(1)
    direct_error = float((after-actual).abs().max())
    if not torch.isfinite(after).all() or not np.isfinite(direct_error) or direct_error>TOL:
        raise ArithmeticError("inconsistent cost")
    row.update(step=float(delta.norm()),train_change=error,mean_q=float(change.mean()),
               max_q=float(change.max()),total_q=float(after.max()-costs.max()),direct_error=direct_error)
    if abs(error)>1e-6:
        row["status"] = "mismatch"
    elif row["mean_q"]>=0:
        row["status"] = "proxy"
    else:
        row["status"] = "accept"
        return proposal,row
    return w,row


def proposals(w, bx, by, memories, arm, key, audit):
    point = w.double()
    g = gradient(point,bx,by)
    norm = float(g.norm())
    if not np.isfinite(norm):
        raise ArithmeticError("nonfinite gradient")
    u = -g/max(norm,1e-12)
    state = build(point,u,memories,2 if arm=="fixed2" else 4) if norm>1e-12 else None
    chosen, row = candidate(w,point,bx,by,memories,u,norm,state,arm,key)
    if not audit:
        return chosen,row,None,0.
    if arm!="target":
        raise ValueError("unexpected branch")
    torch.cuda.synchronize()
    start = perf_counter()
    weights, events = [w.cpu().numpy().copy()], []
    for name in CHOICES:
        if name==arm:
            proposal,r = chosen,row
        else:
            proposal,r = candidate(w,point,bx,by,memories,u,norm,state,name,key)
        ok = r["status"]=="accept"
        e = dict(r, proposed_q=r["mean_q"], proposed_step=r["step"],
                 proposed_change=r["train_change"])
        if not ok:
            e.update(mean_q=0., step=0., train_change=0.)
        events.append(e)
        weights.append(proposal.cpu().numpy().copy())
    data = np.stack(weights), events
    return chosen,row,data,perf_counter()-start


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
            audit = arm=="target" and block in SITES
            update,row,branch,elapsed = proposals(w,bx,by,memories,arm,key,audit)
            w.copy_(update)
            if audit:
                check_start = perf_counter()
                sites.append(branch)
                if not np.array_equal(w.cpu().numpy(), branch[0][CHOICES.index(arm)+1]):
                    raise ArithmeticError("branch mismatch")
                extra += elapsed+perf_counter()-check_start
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
    proposals, tasks = evaluate_sites(seed, models["target"], sites, X[:6000], y[:6000])
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  branches=proposals, details=tasks)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, result)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=29160, stages=120, trajectory=660, seeds=12, branches=810, details=4050)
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
    for number, names in (("12", ("base",)), ("14", ("mean",)), ("18", ("ray","plane"))):
        with (previous(number)/"seeds.csv").open() as f:
            for r in csv.DictReader(f):
                if r["arm"] in names:
                    scores[int(r["seed"]), r["arm"]] = {k: float(r[k]) for k in
                                                        ("worst_damage", "mean_damage", "final_pct")}
    results = {}
    pairs = [(a, b) for a in ARMS for b in ("mean", "base")]
    pairs += [("target","plane"), ("fixed2","ray"), ("fixed4","plane"), ("free4","fixed4"),
              ("plane","fixed2"), ("free4","plane"), ("target","fixed4")]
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
