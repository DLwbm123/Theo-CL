"""Study 22. Control the current training loss on two disjoint sample sets."""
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
from levels import RADIUS, TOL, Model, build
from ranges import SITES, evaluate_sites
from run import write_csv, write_json
from sample import gradient, loss
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/22")
ARMS = ("gate2","extra2","cone2","equal2","joint2","joint4")
CHOICES = ("plane","free4")+ARMS
EXPAND = ("extra2","equal2","joint2","joint4")
CONSTRAIN = ("cone2","equal2","joint2","joint4")
EPS = 1e-6


def draw(seed, task_index, order, size):
    """Independent stream of disjoint-within-block training indices."""
    if size!=54000:
        raise ValueError("training split")
    rng = np.random.default_rng([seed,task_index,2201])
    result = np.empty((BLOCKS,1000),dtype=np.int64)
    for i,seen in enumerate(order.reshape(BLOCKS,1000)):
        mask = np.ones(size,dtype=bool)
        mask[seen] = False
        if mask.sum()!=size-1000:
            raise ValueError("unexpected training order")
        result[i] = rng.choice(np.flatnonzero(mask),1000,replace=False)
        if not mask[result[i]].all():
            raise ArithmeticError("overlap")
    return result


def kkt(m,x,lam,c,mu,mode):
    ell = float(np.linalg.norm(x))
    gap = float(c@x)
    scale = max(np.linalg.norm(m.b),ell*np.linalg.norm(m.K),1e-12)
    residual = max(np.linalg.norm(m.b+m.K@x+lam*x+mu*c)/scale,
                   ell/RADIUS-1.,-lam*ell/scale,abs(lam*(RADIUS-ell))/scale,
                   -(m.eig[0]+lam)*ell/scale)
    if mode=="eq":
        residual = max(residual,abs(gap)/RADIUS)
    elif mode=="ineq":
        residual = max(residual,gap/RADIUS,-mu/scale,abs(mu*gap)/(scale*RADIUS))
    elif mu!=0.:
        raise ArithmeticError("unexpected constraint")
    if not np.isfinite([scale,residual,ell,mu,lam,gap]).all() or residual>TOL or ell<=1e-12:
        raise ArithmeticError("uncertified current constraint")
    return float(residual),float(scale)


def solve(m,c,name):
    """Intersect the trust ball with a halfspace or its boundary."""
    mode = "eq" if name=="equal2" else "ineq" if name in CONSTRAIN else "open"
    free,eta = m.free
    raw_error,_ = kkt(m,free,eta,c,0.,"open")
    active = mode=="eq" or (mode=="ineq" and c@free>0.)
    if active:
        if np.linalg.norm(c)<1e-12:
            raise ArithmeticError("degenerate projected constraint")
        N = np.linalg.qr(c[:,None],mode="complete")[0][:,1:]
        narrow = Model(N.T@m.b,N.T@m.K@N)
        y,lam = narrow.free
        x = N@y
        mu = -float(c@(m.b+m.K@x+lam*x)/(c@c))
    else:
        x,lam,mu = free,eta,0.
    err,scale = kkt(m,x,lam,c,mu,mode)
    gain = m.decrease(x)
    if not 0<gain<=m.gain+TOL:
        raise ArithmeticError("invalid gain")
    info = dict(dim=len(x),active=int(active),length=float(np.linalg.norm(x)),
                gain=gain,scale=scale,multiplier=float(lam),dual=mu,
                residual=err,raw_error=raw_error,raw_length=m.length,raw_gain=m.gain,
                raw_shift=float(eta),raw_slope=float(c@free),slope=float(c@x))
    for tag,vec in (("eig",m.eig),("lin",m.c),("side",m.basis.T@c),
                    ("raw",m.basis.T@free),("coord",m.basis.T@x)):
        for j in range(5):
            info[tag+str(j+1)] = float(vec[j]) if j<len(vec) else None
    return x,info


def subspace(state, q, memories, name):
    _,_,_,h,U,V,models,err = state
    k = 4 if name in ("free4","joint4") else 2
    U,V = U[:k],V[:k]
    if name in EXPAND:
        v = q.clone()
        for _ in range(2):
            v = v-(U@v)@U
        if v.norm()<=1e-12:
            raise ArithmeticError("dependent second direction")
        v = v/v.norm()
        Hv = torch.stack([action(m,v) for m in memories]).mean(0)
        U,V = torch.cat((U,v[None])),torch.cat((V,Hv[None]))
        model = Model((U@h).cpu().numpy(),(V@U.T).cpu().numpy())
        if model.gain<models[k].gain-TOL:
            raise ArithmeticError("subspace nesting")
    else:
        model = models[k]
    c = -(U@q).cpu().numpy()
    return U,V,model,c,k


def surface(point, X, y, Y, t, u, q, n, radius, norms, base):
    """Use the fixed two-normal Jacobian at the endpoint. Preserve the step length."""
    a,parallel,b = norms
    v = n-n.dot(u)*u-n.dot(q)*q
    if v.norm()<=1e-12:
        return None
    v = v/v.norm()
    h,k = n.dot(u),n.dot(q)
    for _ in range(8):
        side = (1.-h*h-k*k).clamp_min(0.).sqrt()
        p = point+radius*(h*u+k*q+side*v)
        first = loss(p,X,y)[0]-base[0]
        second = loss(p,Y,t)[0]-base[1]
        dh = first/(a*radius)
        dk = (second/radius+parallel*dh)/b
        h,k = h+dh,k+dk
    if not torch.isfinite(torch.stack((h,k))).all():
        raise ArithmeticError("nonfinite normal solve")
    if h*h+k*k>=1.:
        return None
    p = point+radius*(h*u+k*q+(1.-h*h-k*k).sqrt()*v)
    return p.float()


def candidate(w, point, data, memories, u, q, norms, base, state, name, key):
    X,y,Y,t = data
    offsets,slopes,costs,h,_,_,models,err = state
    U,V,m,c,k = subspace(state,q,memories,name)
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
    if name=="equal2" or (name in CONSTRAIN and db>EPS):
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
    elif (name=="equal2" and abs(db)>EPS) or ((name in CONSTRAIN or name=="gate2") and db>EPS):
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
    state = build(point,u,memories,4 if arm=="joint4" or audit else 2)
    if state is None:
        raise ArithmeticError("degenerate historical basis")
    def at(name):
        return candidate(w,point,data,memories,u,q,norms,base,state,name,key)
    chosen,row = at(arm)
    if not audit:
        return chosen,row,None,0.
    if arm!="joint2":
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
            audit = arm=="joint2" and block in SITES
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
    proposals, tasks = evaluate_sites(seed, models["joint2"], sites, X[:6000], y[:6000])
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  branches=proposals, details=tasks)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, result)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=43740, stages=180, trajectory=990, seeds=18, branches=1080, details=5400)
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
                          ("19", ("free4",)), ("21", ("metric4",))):
        with (previous(number)/"seeds.csv").open() as f:
            for r in csv.DictReader(f):
                if r["arm"] in names:
                    scores[int(r["seed"]), r["arm"]] = {k: float(r[k]) for k in
                                                        ("worst_damage", "mean_damage", "final_pct", "old_loss", "acquired_pct")}
    results = {}
    pairs = [(a, b) for a in ARMS for b in ("mean", "base")]
    pairs += [(a,"plane") for a in ARMS]
    pairs += [("joint2","gate2"),("joint2","extra2"),("joint2","cone2"),("joint2","equal2"),
              ("cone2","gate2"),("joint4","joint2"),("joint4","free4"),
              ("joint2","metric4"),("joint4","metric4")]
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
