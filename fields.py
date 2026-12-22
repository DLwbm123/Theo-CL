"""Study 21. Use the local historical response to bound a cumulative correction."""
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
from paths import add_kl, previous
from levels import RADIUS, TOL, Model, build, empty
from ranges import SITES, evaluate_sites
from run import write_csv, write_json
from sample import gradient, loss
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/21")
ARMS = ("norm2","metric2","norm4","match4","metric4")
CHOICES = ("plane","free4")+ARMS
METRIC = ("metric2","metric4")
SHORT = ("norm2","metric2","plane")


def energy(m, x):
    return .5*float(x@(m.K@x))


def constrained(m, budget):
    """Minimize the historical model subject to two quadratic constraints.

    Return the point, the ball multiplier after rescaling, and the
    reciprocal of one plus the energy multiplier.
    """
    if budget<=0 or not np.isfinite(budget) or m.eig[0]<=0:
        raise ArithmeticError("degenerate energy model")
    free, lam = m.free
    if energy(m,free)<=budget:
        return free,lam,1.
    z = -m.c/m.eig
    t = np.sqrt(2.*budget/float(z@(m.eig*z)))
    if t*np.linalg.norm(z)<=RADIUS:
        return m.basis@(t*z),0.,float(t)
    # Both boundaries bind. On the sphere the energy rises with shift.
    lo,hi = 0.,lam
    if not hi>0:
        raise ArithmeticError("missing shift bracket")
    for _ in range(100):
        shift = .5*(lo+hi)
        y = -m.c/(m.eig+shift)
        t = RADIUS/np.linalg.norm(y)
        z = t*y
        actual = .5*float(z@(m.eig*z))
        if abs(actual-budget)<=1e-13*budget:
            break
        if actual>budget:
            hi = shift
        else:
            lo = shift
    return m.basis@z,shift,float(t)


def certificate(m, x, lam, t, radius, budget=None):
    ell = float(np.linalg.norm(x))
    z = m.basis.T@x
    scale = max(t*float(np.linalg.norm(m.c)),ell*float(np.linalg.norm(m.eig)),1e-12)
    cost = energy(m,x)
    gap = max(np.linalg.norm(t*m.c+(m.eig+lam)*z)/scale,
              ell/radius-1.,-lam*ell/scale,abs(lam*(radius-ell))/scale,t-1.)
    if budget is not None:
        gap = max(gap,cost/budget-1.,abs((1.-t)*(budget-cost))/budget)
    elif t!=1.:
        raise ArithmeticError("unpriced step has energy multiplier")
    if (not np.isfinite([gap,cost,scale,lam,t,ell]).all() or gap>TOL or
            not t>0 or ell<=1e-12 or m.eig[0]<=0):
        raise ArithmeticError("invalid subproblem")
    return float(gap)


def solution(m, a, rule, entry):
    """All variants use the same cumulative tangent basis at a shared state."""
    local = Model(a,m.K)
    y,eta = local.free
    radius = local.length
    quota = energy(local,y)
    if quota>entry+TOL:
        raise ArithmeticError("excess local response")
    local_error = certificate(local,y,eta,1.,RADIUS)
    star,mu,tau = constrained(m,quota)
    joint_error = certificate(m,star,mu,tau,RADIUS,quota)
    level = min(RADIUS,float(np.linalg.norm(star)))
    cap, t = RADIUS,1.
    if rule in METRIC:
        x,lam,t = star,mu,tau
    elif rule in ("norm2","norm4","match4"):
        cap = level if rule=="match4" else radius
        x,lam = m.ball(cap)
    elif rule in ("plane","free4"):
        x,lam = m.free
    else:
        raise ValueError(rule)
    gap = certificate(m,x,lam,t,cap,quota if rule in METRIC else None)
    length = float(np.linalg.norm(x))
    if rule=="match4" and (abs(length-level)>TOL or m.decrease(x)+TOL<m.decrease(star)):
        raise ArithmeticError("length control")
    if m.decrease(x)>m.gain+TOL or m.decrease(x)<=0:
        raise ArithmeticError("invalid cumulative gain")
    info = dict(dim=len(x),length=length,gain=m.decrease(x),residual=gap,
                scale=max(t*float(np.linalg.norm(m.c)),length*float(np.linalg.norm(m.eig)),1e-12),
                multiplier=float(lam),factor=t,cap=cap,energy=energy(m,x),local_norm=radius,
                local_gain=local.decrease(y),local_shift=float(eta),quota=quota,
                local_error=local_error,joint_norm=level,joint_shift=float(mu),joint_factor=tau,
                joint_error=joint_error,joint_gain=m.decrease(star),joint_energy=energy(m,star),
                match_error=abs(level-length) if rule=="match4" else 0.)
    for label,values in (("eig",m.eig),("lin",m.c),("recent",m.basis.T@a),
                         ("local",m.basis.T@y),("joint",m.basis.T@star),("coord",m.basis.T@x)):
        for i in range(4):
            info[label+str(i+1)] = float(values[i]) if i<len(x) else None
    return x,info


def retract(w, X, y, u, v, Hu, Hv, row):
    """Intersect every search ray with the permitted quadratic budget."""
    base = loss(w,X,y)[0]
    length = row["length"]
    uu = .5*u.dot(Hu)
    vv = .5*v.dot(Hv)
    uv = .5*(u.dot(Hv)+v.dot(Hu))
    row.update(uu=float(uu),vv=float(vv),uv=float(uv),angle_cos=None,arc_length=None,
               arc_energy=None,written_energy=None,increment_change=None)
    if abs(row["vv"]*length**2-row["energy"])>TOL:
        raise ArithmeticError("inconsistent tangent curvature")
    priced = row["arm"] in METRIC

    def move(c):
        s = (1-c.square()).clamp_min(0.).sqrt()
        cost = c*c*uu+s*s*vv+c*s*uv
        radius = w.new_tensor(length)
        if priced:
            radius = torch.minimum(radius,(row["quota"]/cost.clamp_min(1e-30)).sqrt())
        return w+radius*(c*u+s*v),radius,cost*radius.square()

    lo,hi = w.new_tensor(-1.),w.new_tensor(1.)
    left,right = loss(torch.stack([move(lo)[0],move(hi)[0]]),X,y)
    if not torch.isfinite(torch.stack((base,left,right))).all():
        raise ArithmeticError("invalid bracket")
    if not left>=base>=right:
        return None
    for _ in range(24):
        mid = .5*(lo+hi)
        high = loss(move(mid)[0],X,y)[0]>base
        lo,hi = torch.where(high,mid,lo),torch.where(high,hi,mid)
    c = .5*(lo+hi)
    proposal,radius,cost = move(c)
    next_point = proposal.float()
    error = float(loss(next_point.double(),X,y)[0]-base)
    row.update(angle_cos=float(c),arc_length=float(radius),arc_energy=float(cost))
    if not np.isfinite([error,float(radius),float(cost)]).all() or float(cost)<-TOL:
        raise ArithmeticError("nonfinite arc")
    if priced and row["arc_energy"]>row["quota"]+1e-12:
        raise ArithmeticError("unbounded arc")
    return next_point,error


def candidate(w, point, X, y, memories, u, norm, state, rule, key, signal):
    row = empty(key,rule)
    row.update(grad_norm=norm)
    if state is None:
        raise ArithmeticError("degenerate tangent problem")
    offsets,slopes,costs,h,U,H,models,orthogonal = state
    k = 2 if rule in SHORT else 4
    Hv,Hu,entry,delta_norm,start_cost = signal
    a = (U[:k]@Hv).cpu().numpy()
    x,info = solution(models[k],a,rule,entry)
    row.update(entry=entry,move_norm=delta_norm,start_cost=start_cost)
    row.update(**info, orthogonal=orthogonal, before_avg=float(costs.mean()),
               before_max=float(costs.max()))
    for k,m in models.items():
        row["radius"+str(k)] = m.length
        row["gain"+str(k)] = m.gain
    length = row["length"]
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
    res = retract(point,X,y,u,d/length,Hu,Hd/length,row)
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
    written = .5*float(products.mean(0).dot(delta))
    row.update(written_energy=written,increment_change=float(Hv.dot(delta))+written)
    if not np.isfinite([written,row["increment_change"]]).all() or abs(written-row["arc_energy"])>TOL:
        raise ArithmeticError("invalid rounded cost")
    if row["step"]>length+1e-7 or (rule in METRIC and written>row["quota"]+1e-10):
        row["status"] = "budget"
    elif abs(error)>1e-6:
        row["status"] = "mismatch"
    elif row["mean_q"]>=0:
        row["status"] = "proxy"
    else:
        row["status"] = "accept"
        return proposal,row
    return w,row



def proposals(w, bx, by, memories, arm, key, audit, start_point):
    point = w.double()
    g = gradient(point,bx,by)
    norm = float(g.norm())
    if not np.isfinite(norm):
        raise ArithmeticError("nonfinite gradient")
    u = -g/max(norm,1e-12)
    state = build(point,u,memories,2 if arm in SHORT else 4) if norm>1e-12 else None
    if state is None:
        raise ArithmeticError("degenerate tangent basis")
    move = point-start_point
    def product(z):
        return torch.stack([action(m,z) for m in memories]).mean(0)
    Hv,Hu = product(move),product(u)
    entry = .5*float(move.dot(Hv))
    start_cost = float(state[2].mean()-state[3].dot(move))+entry
    if not np.isfinite([entry,start_cost]).all() or entry<=0 or start_cost<-TOL:
        raise ArithmeticError("invalid block increment")
    signal = Hv,Hu,entry,float(move.norm()),start_cost
    chosen,row = candidate(w,point,bx,by,memories,u,norm,state,arm,key,signal)
    if not audit:
        return chosen,row,None,0.
    if arm!="metric4":
        raise ValueError("unexpected branch")
    torch.cuda.synchronize()
    start = perf_counter()
    weights, events = [w.cpu().numpy().copy()], []
    for name in CHOICES:
        if name==arm:
            proposal,r = chosen,row
        else:
            proposal,r = candidate(w,point,bx,by,memories,u,norm,state,name,key,signal)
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
        start_point = w.double()

        def finish(block, idx):
            nonlocal extra,start_point
            key = dict(seed=seed, task=t+1, block=block)
            bx = current.index_select(0, idx).double()
            by = labels.index_select(0, idx).double()
            audit = arm=="metric4" and block in SITES
            update,row,branch,elapsed = proposals(w,bx,by,memories,arm,key,audit,start_point)
            w.copy_(update)
            start_point = w.double()
            if block>1:
                last = events[-1]
                expected = last["before_avg"]+(last["mean_q"] if last["status"]=="accept" else 0.)
                if abs(row["start_cost"]-expected)>TOL:
                    raise ArithmeticError("broken block chain")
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
    proposals, tasks = evaluate_sites(seed, models["metric4"], sites, X[:6000], y[:6000])
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  branches=proposals, details=tasks)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, result)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=36450, stages=150, trajectory=825, seeds=15, branches=945, details=4725)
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
    for number, names in (("12", ("base",)), ("14", ("mean",)), ("18", ("ray","plane")),
                          ("19", ("free4",)), ("20", ("trace2","trace4","price4"))):
        with (previous(number)/"seeds.csv").open() as f:
            for r in csv.DictReader(f):
                if r["arm"] in names:
                    scores[int(r["seed"]), r["arm"]] = {k: float(r[k]) for k in
                                                        ("worst_damage", "mean_damage", "final_pct", "old_loss", "acquired_pct")}
    results = {}
    pairs = [(a, b) for a in ARMS for b in ("mean", "base")]
    pairs += [(a,"plane") for a in ARMS]
    pairs += [("metric4","norm4"),("metric4","match4"),("metric2","norm2"),
              ("metric4","metric2"),("norm4","norm2"),("metric4","price4"),
              ("metric4","free4"),("norm4","free4"),("metric2","trace2"),("norm2","trace2"),
              ("metric4","trace4"),("norm4","trace4")]
    for left, right in pairs:
        group = {}
        for metric in ("worst_damage", "mean_damage", "final_pct", "old_loss", "acquired_pct"):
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
