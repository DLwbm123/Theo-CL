"""Study 23. The marginal value of one direction for a cumulative quadratic."""
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from blocks import BLOCKS, Schedule, action, evaluate, finite_step
from engine import fit, storage_guard, views
from pairs import draw, solve, subspace, surface, EPS
from panels import factors, groups
from paths import add_kl
from levels import TOL, Model, build
from ranges import SITES, evaluate_sites
from run import write_csv, write_json
from sample import gradient, loss
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/23")
SEEDS = (3,4,5,6,7)
ARMS = ("plane","extra2","joint2","krylov3","random3","shuffle3")
CHOICES = ARMS
PAIRS = [(a,"plane") for a in ARMS[1:]]+[
    ("extra2",a) for a in ARMS[2:]]


def direction(state,u,q,memories,name,data,key):
    """Hold the two historical axes fixed and vary the origin of the third."""
    _,_,_,h,U,V,models,_ = state
    if name in ("plane","extra2","joint2"):
        return subspace(state,q,memories,name)
    if name=="krylov3":
        U,V = U[:3],V[:3]
        if len(U)!=3:
            raise ArithmeticError("missing historical axis")
        m = Model((U@h).cpu().numpy(), (V@U.T).cpu().numpy())
        return U,V,m,-(U@q).cpu().numpy(),2
    point,Y,t = data
    seed = [key["seed"],key["task"],key["block"]]
    if name=="random3":
        v = point.new_tensor(np.random.default_rng(seed+[2301]).standard_normal(len(point)))
    elif name=="shuffle3":
        idx = np.random.default_rng(seed+[2302]).permutation(len(t))
        alt = t.index_select(0, torch.as_tensor(idx,device=t.device))
        v = -gradient(point,Y,alt)
    else:
        raise ValueError("unknown direction")
    v = v-u.dot(v)*u
    if v.norm()<=1e-12:
        raise ArithmeticError("dependent axis")
    U,V,m,_,k = subspace(state,v/v.norm(),memories,"extra2")
    return U,V,m,-(U@q).cpu().numpy(),k


def marginal(m,lam):
    """Extra dual objective at a common ball multiplier."""
    K, b = m.K, m.b
    solve_at = K[:2,:2]+lam*np.eye(2)
    a = K[:2,2]
    residual = float(b[2]-a@np.linalg.solve(solve_at,b[:2]))
    s = float(K[2,2]+lam-a@np.linalg.solve(solve_at,a))
    if not np.isfinite([residual,s]).all() or s<=0:
        raise ArithmeticError("nonpositive Schur complement")
    return s,residual,.5*residual**2/s


def certificate(base, m, x, q, u, U, V, h, name):
    """The two bounds concern the open trust ball, before the B constraint."""
    z,lam = base.free
    y,eta = m.free
    gap = m.gain-base.gain
    drift = max(float(np.max(abs(m.K[:2,:2]-base.K))),float(np.max(abs(m.b[:2]-base.b))))
    if drift>1e-11 or not np.isfinite(drift):
        raise ArithmeticError("inconsistent nested restriction")
    r = h+h.new_tensor(z)@(V[:2]+lam*U[:2])
    r = r-r.dot(u)*u
    r = r-(U[:2]@r)@U[:2]
    projected = float(r.norm())
    out = dict(b1=float(m.b[0]), b2=float(m.b[1]), b3=None, k11=float(m.K[0,0]),
               k12=float(m.K[0,1]), k22=float(m.K[1,1]), k13=None, k23=None, k33=None,
               z1=float(z[0]), z2=float(z[1]), plane_shift=float(lam), restriction_error=drift,
               remainder=projected, coordinate=None, raw_coordinate=None, overlap=None,
               alignment=None, schur=None, rho=None, upper=0., schur_new=None, rho_new=None,
               lower=0., gap=gap, bound_error=0.)
    if len(m.b)==2:
        if name!="plane" or gap!=0.:
            raise ArithmeticError("invalid reference")
        return out
    s,num,upper = marginal(m,lam)
    t,num_new,lower = marginal(m,eta)
    product = float(U[2]@r)
    error = max(0.,gap-upper,lower-gap,-gap,abs(product-num),abs(float(y[2])*t+num_new))
    if not np.isfinite([projected,gap,upper,lower,product,error]).all() or error>1e-10:
        raise ArithmeticError("direction value bound")
    alignment = abs(product)/projected if projected>1e-12 else None
    out.update(b3=float(m.b[2]), k13=float(m.K[0,2]), k23=float(m.K[1,2]),
               k33=float(m.K[2,2]), coordinate=float(x[2]),raw_coordinate=float(y[2]),
               overlap=float(U[2]@q), alignment=alignment, schur=s, rho=num, upper=upper,
               schur_new=t, rho_new=num_new, lower=lower, bound_error=error)
    return out


def candidate(w, point, data, memories, u, q, norms, base, state, name, key):
    X,y,Y,t = data
    offsets,slopes,costs,h,_,_,models,err = state
    U,V,m,c,k = direction(state,u,q,memories,name,(point,Y,t),key)
    gram = U@U.T-torch.eye(len(U),device=w.device,dtype=point.dtype)
    orth = max(err,float(gram.abs().max()),float((U@u).abs().max()),
               abs(float(u.dot(q))),abs(float(q.norm())-1.))
    if not np.isfinite(orth) or orth>TOL:
        raise ArithmeticError("bad basis")
    x,info = solve(m,c,name)
    row = dict(**key,arm=name,status="unset",**info,orthogonal=orth,
               before_avg=float(costs.mean()),before_max=float(costs.max()),
               grad_norm=norms[0],parallel=norms[1],perp=norms[2],
               train_loss=float(base[0]),other_loss=float(base[1]),
               nested_gain=models[k].gain,nested_length=models[k].length)
    row.update(certificate(models[k],m,x,q,u,U,V,h,name))
    coeff = point.new_tensor(x)
    d,Hd = coeff@U,coeff@V
    l = info["length"]
    row["model_error"] = abs(float((h+.5*Hd).dot(d))+info["gain"])
    row["tangent_error"] = max(abs(float(d.dot(u))),abs(float(d.dot(q))+info["slope"]))
    if max(row["model_error"],row["tangent_error"])>TOL:
        raise ArithmeticError("ambient model check")
    row.update(joint=0,pre_first=None,pre_second=None,step=None,train_change=None,
               other_change=None,first_coord=None,second_coord=None,cosine=None,mean_q=None,
               max_q=None,total_q=None,direct_error=None)
    initial = finite_step(point,X,y,u,d/l,l)
    if initial is None:
        row["status"] = "bracket"
        return w,row
    proposal,da = initial
    db = float(loss(proposal.double(),Y,t)[0]-base[1])
    if not np.isfinite(db):
        raise ArithmeticError("invalid secondary loss")
    row.update(pre_first=da,pre_second=db)
    if name=="joint2" and db>EPS:
        row["joint"] = 1
        proposal = surface(point,X,y,Y,t,u,q,d/l,l,norms,base)
        if proposal is None:
            row["status"] = "surface"
            return w,row
        da = float(loss(proposal.double(),X,y)[0]-base[0])
        db = float(loss(proposal.double(),Y,t)[0]-base[1])
    delta = proposal.double()-point
    step = float(delta.norm())
    products = torch.stack([action(m0,delta) for m0 in memories])
    change = (slopes+.5*products)@delta
    after = costs+change
    actual = .5*((offsets+delta)*(slopes+products)).sum(1)
    error = float((after-actual).abs().max())
    if not np.isfinite([error,da,db,step]).all() or error>TOL or abs(step-l)>1e-7 or step<=0.:
        raise ArithmeticError("writeback check")
    row.update(step=step,train_change=da,other_change=db,first_coord=float(delta.dot(u)),
               second_coord=float(delta.dot(q)),cosine=float(delta.dot(d))/(l*step),
               mean_q=float(change.mean()),max_q=float(change.max()),
               total_q=float(after.max()-costs.max()),direct_error=error)
    if abs(da)>EPS:
        row["status"] = "mismatch"
    elif name=="joint2" and db>EPS:
        row["status"] = "other"
    elif row["mean_q"]>=0:
        row["status"] = "proxy"
    else:
        row["status"] = "accept"
        return proposal,row
    return w,row


def proposals(w, data, memories, arm, key, audit):
    point = w.double()
    X,y,Y,t = data
    g = gradient(point,X,y)
    second = gradient(point,Y,t)
    a = float(g.norm())
    u = -g/max(a,1e-12)
    parallel = float(second.dot(u))
    normal = second-parallel*u
    b = float(normal.norm())
    if not np.isfinite([a,b,parallel]).all() or min(a,b)<=1e-12:
        raise ArithmeticError("degenerate gradients")
    q = -normal/b
    norms = a,parallel,b
    base = loss(point,X,y)[0],loss(point,Y,t)[0]
    state = build(point,u,memories,3 if arm=="krylov3" or audit else 2)
    if state is None:
        raise ArithmeticError("degenerate historical basis")
    def at(name):
        return candidate(w,point,data,memories,u,q,norms,base,state,name,key)
    chosen,row = at(arm)
    if not audit:
        return chosen,row,None,0.
    if arm!="extra2":
        raise ValueError("unexpected branch")
    torch.cuda.synchronize()
    start = perf_counter()
    weights, events = [w.cpu().numpy().copy()], []
    for name in CHOICES:
        proposal,r = (chosen,row) if name==arm else at(name)
        e = dict(r, proposed_q=r["mean_q"], proposed_step=r["step"],
                 proposed_change=r["train_change"],proposed_other=r["other_change"])
        if r["status"]!="accept":
            e.update(mean_q=0., step=0., train_change=0., other_change=0.)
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
        others = torch.as_tensor(draw(seed,t,order,len(y)),device="cuda") if t else None
        begin = len(events)
        extra = 0.

        def finish(block, idx):
            nonlocal extra
            key = dict(seed=seed, task=t+1, block=block)
            bx = current.index_select(0, idx).double()
            by = labels.index_select(0, idx).double()
            audit = arm=="extra2" and block in SITES
            aux = others[block-1]
            data = bx,by,current.index_select(0,aux).double(),labels.index_select(0,aux).double()
            update,row,branch,elapsed = proposals(w,data,memories,arm,key,audit)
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
def anchor(seed, X, y):
    # Fit the first task just once for all arms. The shuffle is the engine schedule.
    w = np.concatenate([v.ravel() for v in initialize(seed)])
    w = torch.as_tensor(w,device="cuda")
    labels = one_hot(torch.as_tensor(y,dtype=torch.long,device=w.device),10).float()
    order,_ = groups(seed,0,len(y))
    current = torch.as_tensor(inputs(X,permutations(seed)[0]),device=w.device)
    fit(current,labels,w,torch.as_tensor(order,device=w.device),None,None)
    return w.cpu().numpy().copy()


@torch.no_grad()
def run_seed(seed, X, y):
    start = perf_counter()
    first = anchor(seed, X[6000:], y[6000:])
    anchor_seconds = perf_counter()-start
    print("anchor",seed,round(anchor_seconds,3),flush=True)
    if not np.isfinite(first).all():
        raise ArithmeticError("invalid first task")
    if first.dtype != np.float32 or first.shape != (89400,):
        raise ValueError("unexpected anchor")
    models, history, events, stages, sites = {}, {}, [], [], []
    for arm in ARMS:
        path, batch, boundaries, costs, probes = train(seed, arm, X[6000:], y[6000:], first)
        if not np.array_equal(first,path[1]):
            raise ArithmeticError("first task mismatch")
        for stage in boundaries:
            stage["shared_first_seconds"] = anchor_seconds if stage["after"]==1 else 0.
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
    proposals, tasks = evaluate_sites(seed, models["extra2"], sites, X[:6000], y[:6000])
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  branches=proposals, details=tasks)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, result)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=72900, stages=300, trajectory=1650, seeds=30, branches=1350, details=6750)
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
    for left, right in PAIRS:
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
