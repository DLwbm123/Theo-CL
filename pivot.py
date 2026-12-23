"""Study 24. Improve a given endpoint on the joint level set of current losses and step length."""
import csv
import gzip
import math
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import one_hot

from axes import anchor, candidate
from blocks import BLOCKS, Schedule, action, evaluate
from engine import fit, storage_guard, views
from pairs import draw, EPS
from panels import factors, groups
from paths import add_kl, previous
from levels import RADIUS, TOL, build
from ranges import SITES, evaluate_sites
from run import write_csv, write_json
from sample import gradient, loss
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/24")
SEEDS = (3,4,5,6,7)
ARMS = ("turn","start","one")
CHOICES = ("joint2",)+ARMS
PAIRS = [(a,r) for a in ARMS for r in ("joint2","plane","krylov3")]+[
    ("turn","start"),("turn","one")]


def circle(size, linear, matrix):
    """Minimize the exact restricted quadratic on the forward semicircle."""
    a,b = size*linear-size**2*matrix[:,0]
    c,d = size**2*(matrix[1,1]-matrix[0,0]),size**2*matrix[0,1]
    # Derivative multiplied by (1+tan(theta/2)^2)^2, descending powers.
    poly = np.array([d-b,-2*(a+c),-6*d,2*(c-a),b+d])
    angles = [0.,math.pi]
    for z in np.roots(poly):
        if abs(z.imag)<=1e-7*(1.+abs(z.real)) and z.real>=0.:
            angles.append(2.*math.atan(z.real))

    def cost(t):
        x = size*np.array([math.cos(t)-1.,math.sin(t)])
        return float((linear+.5*matrix@x)@x)

    theta = min(angles,key=cost)
    value = cost(theta)
    cs,sn = math.cos(theta),math.sin(theta)
    slope = -a*sn+b*cs+c*sn*cs+d*(cs**2-sn**2)
    kkt = abs(slope) if 0.<theta<math.pi else max(0.,slope if theta else -slope)
    norm = max(abs(a),abs(b),abs(c),abs(d),1e-14)
    err = max(kkt,value-min(cost(i*math.pi/16) for i in range(17)))/norm
    if not np.isfinite([theta,value,err]).all() or err>1e-8 or value>0.:
        raise ArithmeticError("angle minimization")
    return theta,-value,err


def reference(point,w,data,memories,key):
    X,y,Y,t = data
    g,other = gradient(point,X,y),gradient(point,Y,t)
    a = float(g.norm())
    u = -g/max(a,1e-12)
    parallel = float(other.dot(u))
    normal = other-parallel*u
    b = float(normal.norm())
    if not np.isfinite([a,b,parallel]).all() or min(a,b)<=1e-12:
        raise ArithmeticError("reference gradients")
    q = -normal/b
    base = torch.stack((loss(point,X,y)[0],loss(point,Y,t)[0]))
    state = build(point,u,memories,2)
    if state is None:
        raise ArithmeticError("reference basis")
    v,rec = candidate(w,point,data,memories,u,q,(a,parallel,b),base,state,"joint2",key)
    return v,rec,base,state


def row_for(key,name,ref):
    accepted = ref["status"]=="accept"
    fields = ("step","train_change","other_change","mean_q","max_q","total_q")
    row = dict(**key,arm=name,status="accept" if accepted else "skip",
               decision="reference" if accepted else "skip",used=0,attempts=0,
               precision_events=0,precision_coords=0,peak_cast_error=0.,peak_double_error=0.,
               before_avg=ref["before_avg"],before_max=ref["before_max"])
    row.update({k:ref[k] if accepted else 0. for k in fields})
    row.update({k:None for k in (
        "free_size","old_norm","projected_norm","origin_norm","alignment","orthogonal",
        "lin_e","lin_p","h11","h12","h22","angle","predicted","stationary","full_q_error",
        "angle_used","trial_gain","trial_train","trial_other","trial_step","trial_mean",
        "trial_max","trial_worst_shift","trial_direct","trial_move","trial_norm_error",
        "normal_change","trial_cosine")})
    row.update({("ref_"+k):v for k,v in ref.items() if k not in key and k!="arm"})
    return row


def row_products(left, right, *, pairwise):
    """Return left @ right.T, keeping the input precision and device.

    The CNN uses just two or four rows with millions of columns. For those
    products, independent reductions avoid a slow long-K matrix multiply.
    Keep the original reduction order available for the frozen studies.
    """
    if not pairwise:
        return left @ right.T
    a, b = left.unbind(0), right.unbind(0)
    return torch.stack([torch.dot(x, y) for x in a for y in b]).view(len(a), len(b))


def geometry(g,delta,history,initial,name,*,pairwise=False):
    # Rows of N span the selected endpoint normals.
    normals = []
    for a in g:
        v = a.clone()
        for _ in range(2):
            for n in normals:
                v = v-n.dot(v)*n
        if v.norm()<=1e-12:
            return None
        normals.append(v/v.norm())
    N = torch.stack(normals)
    radial = delta-(N@delta)@N
    size = float(radial.norm())
    if size<=1e-12:
        return None
    e = radial/size
    M = torch.cat((N,e[None]))
    def project(v):
        for _ in range(2):
            v = v-(M@v)@M
        return v
    target,source = project(history),project(initial)
    p = -source if name=="start" else -target
    if min(float(target.norm()),float(p.norm()))<=1e-12:
        return None
    p = p/p.norm()
    if p.dot(target)>0:
        p = -p
    all_rows = torch.cat((M,p[None]))
    gram = row_products(all_rows, all_rows, pairwise=pairwise)
    error = float((gram-torch.eye(len(all_rows),device=p.device,dtype=p.dtype)).abs().max())
    if not np.isfinite(error) or error>TOL:
        raise ArithmeticError("endpoint basis")
    info = dict(free_size=size,old_norm=float(history.norm()),projected_norm=float(target.norm()),
                origin_norm=float(source.norm()),alignment=-float(p.dot(target)/target.norm()),
                orthogonal=error)
    return N,e,p,info


def repair(point,data,targets,N,Jinv,x0,length,direction):
    """Eight fixed-Jacobian steps in endpoint normal coordinates on the sphere."""
    X,y,Y,t = data
    x = x0
    for _ in range(8):
        v = point+length*(x@N+(1.-x.dot(x)).clamp_min(0.).sqrt()*direction)
        values = [loss(v,X,y)[0]]
        if len(x)==2:
            values.append(loss(v,Y,t)[0])
        x = x-Jinv@(torch.stack(values)-targets[:len(x)])/length
    if not torch.isfinite(x).all():
        raise ArithmeticError("endpoint repair diverged")
    if x.dot(x)>=1.:
        return None
    v = point+length*(x@N+(1.-x.dot(x)).sqrt()*direction)
    return v,float((x-x0).norm())


def adjacent_round(point,exact,rounded,length,initial_length):
    """Only for a verified length miss introduced by the float32 cast.

    The original point is representable. The two bracketing floats of each
    coordinate also bracket that coordinate's squared displacement. Switch
    roundings toward the target, in order of decreasing squared effect.
    """
    origin = point.cpu().numpy()
    real = exact.cpu().numpy()
    near = rounded.cpu().numpy().copy()
    diff = real-near
    other = np.nextafter(near,np.copysign(np.float32(np.inf),diff.astype(np.float32)))
    old = near.astype(np.float64)-origin
    alt = other.astype(np.float64)-origin
    effect = (alt-old)*(alt+old)
    target = length**2-initial_length**2
    eligible = np.flatnonzero((diff!=0.) & (effect*target>0.))
    if not len(eligible):
        raise ArithmeticError("no bracketing float32 displacement")
    order = eligible[np.argsort(-np.abs(effect[eligible]),kind="stable")]
    count = 1+int(np.argmin(np.abs(np.cumsum(effect[order])-target)))
    ix = order[:count]
    assert np.all((real[ix]-near[ix])*(real[ix]-other[ix])<=0.)
    near[ix] = other[ix]
    return torch.as_tensor(near,device=point.device),count


def evaluate_writeback(w,point,data,base,memories,state):
    X,y,Y,t = data
    offsets,slopes,costs = state[:3]
    z = w.double()
    step = z-point
    ell = float(step.norm())
    da = float(loss(z,X,y)[0]-base[0])
    db = float(loss(z,Y,t)[0]-base[1])
    products = torch.stack([action(m,step) for m in memories])
    diff = (slopes+.5*products)@step
    after = costs+diff
    exact = .5*((offsets+step)*(slopes+products)).sum(1)
    error = float((after-exact).abs().max())
    dq = float(diff.mean())
    if not np.isfinite([error,ell,dq,da,db]).all() or ell<=0.:
        raise ArithmeticError(("invalid endpoint",ell,error,dq,da,db))
    if error>TOL:
        raise ArithmeticError(("endpoint cost",error))
    return step,ell,da,db,diff,after,error,dq


def turn(point,data,memories,key,name,shared):
    v,ref,base,state = shared
    row = row_for(key,name,ref)
    if name=="joint2" or row["status"]=="skip":
        return v,row
    X,y,Y,t = data
    costs,h = state[2:4]
    endpoint = v.double()
    delta = endpoint-point
    length = ref["step"]
    targets = base+point.new_tensor([ref["train_change"],ref["other_change"]])
    g = [gradient(endpoint,X,y)]
    if name!="one":
        g.append(gradient(endpoint,Y,t))
    hd = torch.stack([action(m,delta) for m in memories]).mean(0)
    history = h+hd
    geo = geometry(g,delta,history,h,name)
    if geo is None:
        row["decision"] = "degenerate"
        return v,row
    N,e,p,info = geo
    row.update(info)
    size = row["free_size"]
    E = torch.stack((e,p))
    HE = torch.stack([torch.stack([action(m,a) for m in memories]).mean(0) for a in E])
    linear = (E@history).cpu().numpy()
    matrix = (HE@E.T).cpu().numpy()
    matrix = .5*(matrix+matrix.T)
    if np.linalg.eigvalsh(matrix)[0]<-TOL:
        raise ArithmeticError("invalid restricted curvature")
    theta,gain,gap = circle(size,linear,matrix)
    row.update(lin_e=float(linear[0]),lin_p=float(linear[1]),h11=float(matrix[0,0]),
               h12=float(matrix[0,1]),h22=float(matrix[1,1]),angle=theta,
               predicted=gain,stationary=float(gap))
    change = size*((math.cos(theta)-1.)*e+math.sin(theta)*p)
    hchange = size*((math.cos(theta)-1.)*HE[0]+math.sin(theta)*HE[1])
    error = abs(float((h+.5*(hd+hchange)).dot(delta+change))-ref["mean_q"]+gain)
    row["full_q_error"] = error
    if not np.isfinite(error) or error>1e-10:
        raise ArithmeticError("inconsistent rotation cost")
    if gain<=0.:
        row["decision"] = "stationary"
        return v,row
    Jinv = point.new_tensor(np.linalg.inv((torch.stack(g)@N.T).cpu().numpy()))
    x0 = (N@delta)/length
    for trial in range(3):
        angle = theta/(2**trial)
        cs,sn = math.cos(angle),math.sin(angle)
        direction = cs*e+sn*p
        x = size*np.array([cs-1.,sn])
        row.update({k:None for k in row if k.startswith("trial_")})
        row.update(attempts=trial+1,angle_used=angle,normal_change=None,
                   trial_gain=-float((linear+.5*matrix@x)@x))
        proposal = repair(point,data,targets,N,Jinv,x0,length,direction)
        if proposal is None:
            row["decision"] = "domain"
            continue
        exact,norm = proposal
        w = exact.float()
        step,ell,da,db,diff,after,error,dq = evaluate_writeback(w,point,data,base,memories,state)
        double_length = float((exact-point).norm())
        if not math.isfinite(double_length) or abs(double_length-length)>1e-10:
            raise ArithmeticError(("unrounded length",key,name,trial+1,length,double_length,ell))
        row["peak_double_error"] = max(row["peak_double_error"],abs(double_length-length))
        row["peak_cast_error"] = max(row["peak_cast_error"],abs(ell-length))
        if abs(ell-length)>1e-7:
            before = ell
            print("cast",key["seed"],ARMS.index(name),key["task"],key["block"],trial+1,
                  length,double_length,before,error,flush=True)
            w,count = adjacent_round(point,exact,w,length,before)
            step,ell,da,db,diff,after,error,dq = evaluate_writeback(w,point,data,base,memories,state)
            row["precision_events"] += 1
            row["precision_coords"] += count
            print("adjusted",count,ell,abs(ell-length),flush=True)
        if abs(ell-length)>1e-7:
            raise ArithmeticError(("writeback length",key,name,trial+1,length,double_length,ell))
        row.update(trial_train=da,trial_other=db,trial_step=ell,trial_mean=dq,
                   trial_max=float(diff.max()),trial_worst_shift=float(after.max()-costs.max()),
                   trial_direct=error,trial_move=float((step-delta).norm()),
                   trial_norm_error=abs(ell-length),normal_change=norm,
                   trial_cosine=float(step.dot(delta))/(ell*length))
        if max(abs(da-ref["train_change"]),abs(da))>EPS:
            row["decision"] = "first"
        elif name!="one" and (abs(db-ref["other_change"])>EPS or db>EPS):
            row["decision"] = "second"
        elif dq>=ref["mean_q"]:
            row["decision"] = "proxy"
        else:
            row.update(decision="rotate",used=1,step=ell,train_change=da,other_change=db,
                       mean_q=dq,max_q=row["trial_max"],total_q=row["trial_worst_shift"])
            return w,row
    return v,row


def proposals(w,data,memories,arm,key,audit):
    point = w.double()
    shared = reference(point,w,data,memories,key)
    chosen,row = turn(point,data,memories,key,arm,shared)
    if not audit:
        return chosen,row,None,0.
    if arm!="turn":
        raise ValueError("unexpected branch")
    torch.cuda.synchronize()
    start = perf_counter()
    weights,events = [w.cpu().numpy().copy()],[]
    for name in CHOICES:
        proposal,r = (chosen,row) if name==arm else turn(point,data,memories,key,name,shared)
        events.append(dict(r))
        weights.append(proposal.cpu().numpy().copy())
    return chosen,row,(np.stack(weights),events),perf_counter()-start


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
            audit = arm=="turn" and block in SITES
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
    proposals, tasks = evaluate_sites(seed, models["turn"], sites, X[:6000], y[:6000])
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  branches=proposals, details=tasks)
    tmp = DEST/f"{seed}.part"
    with gzip.open(tmp,"wt",compresslevel=2) as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
    tmp.replace(DEST/f"{seed}.json.gz")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=36450, stages=150, trajectory=825, seeds=15, branches=900, details=4500)
    data = []
    for s in SEEDS:
        with gzip.open(DEST/f"{s}.json.gz","rt") as f:
            data.append(json.load(f))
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
    with (previous("23")/"seeds.csv").open() as f:
        for r in csv.DictReader(f):
            if r["arm"] in ("joint2","plane","krylov3"):
                scores[int(r["seed"]),r["arm"]] = {k:float(r[k]) for k in
                    ("worst_damage","mean_damage","final_pct","old_loss","acquired_pct")}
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
        if (DEST/f"{s}.json.gz").exists():
            print("retained", s, flush=True)
        else:
            run_seed(s, X, y)
    report()
    print("done", storage_guard(), torch.cuda.max_memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
