"""Study 20. Budget a sequence of tangent corrections, including a dual price rule."""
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
from levels import RADIUS, TOL, build, empty
from ranges import SITES, evaluate_sites
from run import write_csv, write_json
from sample import gradient
from theo_cl.data import CACHE
from theo_cl.factors import Matched
from train import initialize, inputs, permutations

DEST = Path("outputs/20")
TRACES = {"trace2":"ray", "trace4":"plane"}
BOUNDED = ("limit4","carry4","price4")
ARMS = tuple(TRACES)+BOUNDED
CHOICES = ("plane","free4","limit4","carry4","price4")
SUPPLY = .01
ROUNDING = 1e-7


def lengths(seed):
    """Use historical training lengths only. No validation score enters this schedule."""
    result = {}
    with (previous("18")/"blocks.csv").open() as src:
        for row in csv.DictReader(src):
            if int(row["seed"])!=seed or row["arm"] not in TRACES.values():
                continue
            key = (row["arm"],int(row["task"]),int(row["block"]))
            length = float(row["length"])
            if (key in result or row["status"]!="accept" or
                    not 0<length<=RADIUS+TOL):
                raise ValueError("invalid reference")
            result[key] = min(RADIUS,length)
    if len(result)!=len(TRACES)*9*BLOCKS:
        raise ValueError("incomplete reference")
    return result


def demand(m, price):
    """Minimize f(x) + price * ||x|| over the original ball."""
    norm = float(np.linalg.norm(m.c))
    if not np.isfinite(price) or price<0:
        raise ValueError("invalid price")
    if price>=norm:
        return np.zeros_like(m.c), 0.
    if price<=m.free[1]*m.length:
        return m.free
    lo = max(0.,m.free[1])
    hi = max(2.*lo, 2.*price*max(1e-12,m.eig[-1])/(norm-price), 1e-12)
    for _ in range(100):
        lam = .5*(lo+hi)
        z = -m.c/(m.eig+lam)
        value = lam*float(np.linalg.norm(z))
        if abs(value-price)<=1e-13*price:
            break
        if value<price:
            lo = lam
        else:
            hi = lam
    return m.basis@z,lam


def verify(m, x, lam, price, cap, sphere=False):
    """The recorded shift is the total shift, including price/length when nonzero."""
    size = float(np.linalg.norm(x))
    if size==0:
        if sphere or price<np.linalg.norm(m.c):
            raise ArithmeticError("invalid zero demand")
        info = dict(dim=len(x), scale=max(float(np.linalg.norm(m.c)),1e-12),
                    multiplier=0., length=0., gain=0., residual=0., match_error=0.)
        for stem,values in (("eig",m.eig),("lin",m.c),("coord",x)):
            for i in range(4):
                info[stem+str(i+1)] = float(values[i]) if i<len(x) else None
        return info
    info = m.certify(x,lam,"fixed",cap if sphere else size)
    if not sphere:
        shift = lam-price/size
        residual = max(info["residual"], size/cap-1., -shift*size/info["scale"],
                       abs(shift*(cap-size))/info["scale"])
        if not np.isfinite(residual) or residual>TOL:
            raise ArithmeticError("priced ball conditions")
        info["residual"] = float(residual)
    return info


def solution(m, rule, available, price):
    traced = rule in TRACES
    cap = available-ROUNDING if rule in BOUNDED else available
    if not 0<cap<=RADIUS:
        raise ArithmeticError("invalid budget")
    wish, shift = demand(m, price)
    desire = verify(m,wish,shift,price,RADIUS)
    if traced:
        x,lam = m.sphere(cap)
    elif desire["length"]>cap:
        x,lam = m.ball(cap)
    else:
        x,lam = wish,shift
    info = verify(m,x,lam,price,cap,traced)
    info.update(available=available, cap=cap, price=price,
                demand=desire["length"], demand_gain=desire["gain"],
                demand_shift=desire["multiplier"], demand_residual=desire["residual"])
    for j in range(1,5):
        info["want"+str(j)] = desire["coord"+str(j)]
    if abs(info["length"]-(cap if traced else min(cap,desire["length"])))>TOL:
        raise ArithmeticError("demand mismatch")
    return x,info


class Account:
    """Keep separate balances for each trajectory and task."""
    def __init__(self, table):
        self.table = table
        self.spent = self.price = 0.
        self.rate = None

    def terms(self, rule, key):
        if rule in TRACES:
            return self.table[TRACES[rule], key["task"], key["block"]],0.
        if rule in ("carry4","price4"):
            available = min(RADIUS, key["block"]*SUPPLY-self.spent)
            return available,self.price if rule=="price4" else 0.
        if rule not in ("limit4","plane","free4"):
            raise ValueError(rule)
        return (SUPPLY if rule=="limit4" else RADIUS),0.

    def record(self, row):
        name = row["arm"]
        if self.rate is None:
            slope = np.linalg.norm([row["lin"+str(j+1)] for j in range(row["dim"])])
            self.rate = float(slope/(RADIUS*np.sqrt(BLOCKS))) if name=="price4" else 0.
        debit = max(row["length"],row["step"]) if row["status"]=="accept" else 0.
        row.update(prior=self.spent, debit=debit, rate=self.rate)
        self.spent += debit
        if name=="price4":
            self.price = max(0., self.price+self.rate*(row["demand"]-SUPPLY))
        row.update(spent=self.spent, next_price=self.price)
        if name in BOUNDED and (debit>row["available"] or self.spent>SUPPLY*row["block"]+1e-12):
            raise ArithmeticError("prefix budget exceeded")


def candidate(w, point, X, y, memories, u, norm, state, rule, key, account):
    row = empty(key,rule)
    row.update(grad_norm=norm)
    if state is None:
        raise ArithmeticError("degenerate tangent problem")
    offsets,slopes,costs,h,U,H,models,orthogonal = state
    k = 2 if rule in ("trace2","plane") else 4
    available,price = account.terms(rule,key)
    x,info = solution(models[k],rule,available,price)
    row.update(balance_in=account.spent)
    row.update(**info, orthogonal=orthogonal, before_avg=float(costs.mean()),
               before_max=float(costs.max()))
    for k,m in models.items():
        row["radius"+str(k)] = m.length
        row["gain"+str(k)] = m.gain
    length = row["length"]
    if length==0:
        row.update(status="zero", bound=0., slope_norm=float((h-u.dot(h)*u).norm()), slope_dot=0.,
                   step=0., train_change=0., mean_q=0., max_q=0., total_q=0.,
                   direct_error=0., model_error=0.)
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
    if rule in BOUNDED and max(row["step"],length)>available:
        row["status"] = "budget"
    elif abs(error)>1e-6:
        row["status"] = "mismatch"
    elif row["mean_q"]>=0:
        row["status"] = "proxy"
    else:
        row["status"] = "accept"
        return proposal,row
    return w,row


def proposals(w, bx, by, memories, arm, key, audit, account):
    point = w.double()
    g = gradient(point,bx,by)
    norm = float(g.norm())
    if not np.isfinite(norm):
        raise ArithmeticError("nonfinite gradient")
    u = -g/max(norm,1e-12)
    state = build(point,u,memories,2 if arm=="trace2" else 4) if norm>1e-12 else None
    chosen, row = candidate(w,point,bx,by,memories,u,norm,state,arm,key,account)
    if not audit:
        return chosen,row,None,0.
    if arm!="price4":
        raise ValueError("unexpected branch")
    torch.cuda.synchronize()
    start = perf_counter()
    weights, events = [w.cpu().numpy().copy()], []
    for name in CHOICES:
        if name==arm:
            proposal,r = chosen,row
        else:
            proposal,r = candidate(w,point,bx,by,memories,u,norm,state,name,key,account)
        ok = r["status"]=="accept"
        e = dict(r, proposed_q=r["mean_q"], proposed_step=r["step"],
                 proposed_change=r["train_change"])
        if not ok:
            e.update(mean_q=0., step=0., train_change=0.)
        events.append(e)
        weights.append(proposal.cpu().numpy().copy())
    data = np.stack(weights), events
    return chosen,row,data,perf_counter()-start


def bounds(group):
    """Upper bound for the visited sequence of models with the same prefix constraints."""
    potential = tail = supply_term = attained = unbounded = 0.
    for r in reversed(group):
        tail = max(tail,r["price"])
        supply_term += SUPPLY*tail
        potential += r["demand_gain"]-r["price"]*r["demand"]
        unbounded += r["gain4"]
        if r["status"]=="accept":
            attained += r["gain"]
    bound = min(unbounded,potential+supply_term)
    if not np.isfinite([attained,bound]).all() or attained>bound+TOL:
        raise ArithmeticError("sequence bound")
    return dict(achieved=attained, upper=bound, unrestricted=unbounded,
                utility=potential, supply_term=supply_term)


def train(seed, arm, X, y, first, table):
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
        account = Account(table)

        def finish(block, idx):
            nonlocal extra
            key = dict(seed=seed, task=t+1, block=block)
            bx = current.index_select(0, idx).double()
            by = labels.index_select(0, idx).double()
            audit = arm=="price4" and block in SITES
            update,row,branch,elapsed = proposals(w,bx,by,memories,arm,key,audit,account)
            account.record(row)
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
        limits = (bounds(events[begin:]) if arm in BOUNDED and t else
                  dict.fromkeys(("achieved","upper","unrestricted","utility","supply_term")))
        stages.append(dict(seed=seed, arm=arm, after=t+1, blocks=count,
                           accepted=accepted, seconds=seconds, branch_seconds=extra,
                           spent=account.spent, **limits))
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
    table = lengths(seed)
    for arm in ARMS:
        path, batch, boundaries, costs, probes = train(seed, arm, X[6000:], y[6000:], first, table)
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
    proposals, tasks = evaluate_sites(seed, models["price4"], sites, X[:6000], y[:6000])
    result = dict(blocks=events, stages=stages, trajectory=trajectory, seeds=scores,
                  branches=proposals, details=tasks)
    tmp = DEST/f"{seed}.part"
    write_json(tmp, result)
    tmp.replace(DEST/f"{seed}.json")
    print("saved", seed, storage_guard(), flush=True)


def report():
    counts = dict(blocks=36450, stages=150, trajectory=825, seeds=15, branches=675, details=3375)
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
                          ("19", ("fixed2","fixed4","target","free4"))):
        with (previous(number)/"seeds.csv").open() as f:
            for r in csv.DictReader(f):
                if r["arm"] in names:
                    scores[int(r["seed"]), r["arm"]] = {k: float(r[k]) for k in
                                                        ("worst_damage", "mean_damage", "final_pct", "old_loss", "acquired_pct")}
    results = {}
    pairs = [(a, b) for a in ARMS for b in ("mean", "base")]
    pairs += [("price4","carry4"),("price4","limit4"),("carry4","limit4"),
              ("trace2","ray"),("trace4","plane"),("trace2","fixed2"),("trace4","fixed4"),
              ("price4","trace4"),("price4","target")]
    pairs += [(a,b) for a in BOUNDED for b in ("plane","free4")]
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
