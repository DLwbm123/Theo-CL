"""Paired train-only forecasts and independent matched-gain measurements."""
import csv
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.linalg import cholesky, eigh, qr, solve
from scipy.optimize import brentq

from theo_cl.data import CACHE
from theo_cl.matrix import extend_basis

ROOT = Path(__file__).resolve().parent / "results" / "38"
LEVELS = (.001, .002, .005, .01, .02, .04, .08, .16)
SEEDS = range(40, 52)
RULES = ("GPM", "SGP", "OWM", "SC-GPM", "raw")
N = 54000


def write(name, rows):
    if sum(p.stat().st_size for p in ROOT.iterdir() if p.is_file()) >= 90_000_000:
        raise OSError("output limit")
    path = ROOT / (name+".csv")
    with path.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    assert path.stat().st_size < 10_000_000


def inner(x, y):
    return float(np.vdot(x, y))


def fit(f, z):
    return solve(f, z, assume_a="pos")


def moments(x, y):
    return x.T@x/len(x), x.T@np.eye(10)[y]/len(x)


def permuted(stats, p):
    f, z = stats
    return f[np.ix_(p,p)], z[p]


def images():
    with np.load(CACHE, allow_pickle=False) as src:
        x, y = src["x_train"], src["y_train"]
    assert x.shape==(60000,28,28) and y.shape==(60000,)
    x = x[:,4:24,4:24].reshape(-1,10,2,10,2).mean((2,4)).reshape(-1,100)/255.
    return x[6000:], y[6000:], x[:6000], y[:6000]


def filters(f, basis, importance, usage, total):
    """Equivalent factors of X'X give exactly the full-data projection rules."""
    eye = np.eye(len(f))
    root = cholesky(f)
    basis = extend_basis(basis, root, .95)
    sigma = np.linalg.norm(root@basis, axis=0)
    strength = 4*sigma/(3*sigma+sigma.max())
    strength[:len(importance)] += importance
    strength = np.minimum(strength, 1.)
    free = qr(basis, mode="full")[0][:,basis.shape[1]:]
    hard = free@free.T
    soft = hard+(basis*(1.-strength))@basis.T
    owm = fit(eye + N*total, eye)
    vals, vecs = eigh(f)
    k = np.searchsorted(np.cumsum(vals[::-1]), .98*vals.sum())+1
    relative = vals[-k:] / vals[-1]
    usage = usage + (vecs[:,-k:]*(11*relative/(1+10*relative)))@vecs[:,-k:].T
    lam, axes = eigh(usage)
    def passed(c):
        return np.clip(1+c-lam, 0., 1.)
    reserve = .15*len(f)
    c = 0. if passed(0.).sum()>=reserve else brentq(lambda b: passed(b).sum()-reserve, 0., lam[-1]+1)
    sc = (axes*passed(c))@axes.T
    assert abs(np.trace(hard)-free.shape[1])<1e-8
    assert np.trace(hard@f) <= .05000001*np.trace(f)
    assert np.trace(sc)>=reserve-1e-8
    assert np.linalg.norm(soft@free-free)<1e-8 and np.all((strength>=0)&(strength<=1))
    return (basis,strength,usage), free, dict(zip(RULES,(hard,soft,owm,sc,eye), strict=True))


@dataclass
class Geometry:
    f: np.ndarray
    g: np.ndarray
    h: np.ndarray
    b: np.ndarray

    @classmethod
    def at(cls, w, now, past):
        f, z = now
        h, t = past
        return cls(f,z-f@w,h,h@w-t)

    def gain(self, u):
        return inner(2*self.g-self.f@u, u)

    def cost(self, u):
        return inner(2*self.b+self.h@u, u)

    def ceiling(self, free=None):
        if free is None:
            return inner(self.g,fit(self.f,self.g))
        if not free.shape[1]:
            return 0.
        g = free.T@self.g
        return inner(g,fit(free.T@self.f@free,g))

    def match(self, direction, s):
        if direction is None or np.linalg.norm(direction)<1.e-14:
            return None, 0.
        a = inner(self.g,direction)
        b = inner(direction,self.f@direction)
        peak = max(a,0.)**2/b
        if a<=0 or peak<s-1.e-12:
            return None, peak
        # Smallest positive root of 2*a*t - b*t*t = s, rationalized.
        u = direction*(s/(a+np.sqrt(max(0.,a*a-b*s))))
        assert abs(self.gain(u)-s)<1.e-9
        return u, peak


class Curve:
    """Use one F-orthonormal generalized eigenbasis for the entire curve."""
    def __init__(self, problem):
        self.p = problem
        self.h, self.v = eigh(problem.h, problem.f)
        assert self.h[0]>0
        self.g = self.v.T@problem.g
        self.b = self.v.T@problem.b
        self.ceiling = inner(self.g,self.g)
        assert abs(self.ceiling-problem.ceiling())<1.e-8

    def optimum(self,s):
        if s>self.ceiling:
            return None, None, None
        h = self.h[:,None]
        if s==self.ceiling:
            raise ArithmeticError("endpoint requires a separate infinite-price limit")
        target = self.ceiling-s
        mass = np.square(self.h[:,None]*self.g+self.b).sum(axis=1)
        def gap(price):
            return (mass/(self.h+price)**2).sum()-target
        mu = 0.
        if gap(0.)>0:
            hi = np.sqrt(mass.sum()/target)+1.
            mu = brentq(gap,0.,hi,xtol=1.e-14)
        u = self.v@((mu*self.g-self.b)/(h+mu))
        p = self.p
        error = max(0., s-p.gain(u), abs(mu*(p.gain(u)-s)),
                    np.linalg.norm((p.h+mu*p.f)@u+p.b-mu*p.g))
        if error>1.e-8:
            raise ArithmeticError(("KKT",error))
        return u, mu, float(error)

    def check(self,u,solution,s):
        opt,mu,_ = solution
        p = self.p
        diff = u-opt
        extra = inner(diff,(p.h+mu*p.f)@diff)+mu*(p.gain(u)-s)
        residual = abs((p.cost(u)-p.cost(opt))-extra)
        assert residual<1.e-8 and extra>=-1.e-8
        return residual


def zero_slope(p):
    return Geometry(p.f,p.g,p.h,np.zeros_like(p.b))


def forecast(stats):
    """Finish every training decision before constructing any validation moment."""
    locked = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = [rng.permutation(100) for _ in range(10)]
        blocks = [permuted(stats,p) for p in order]
        state = (np.empty((100,0)),np.zeros(0),np.zeros((100,100)))
        hf = hf2 = hz = hz2 = 0.
        for t in range(1,10):
            f, z = blocks[t-1]
            hf, hz = hf+f, hz+z
            hf2, hz2 = .5*hf2+f, .5*hz2+z
            state, free, ops = filters(f,*state,hf)
            past = (hf/t,hz/t)
            for origin,w in (("pooled",fit(*past)), ("recent",fit(hf2,hz2))):
                p = Geometry.at(w,blocks[t],past)
                curve, centered = Curve(p), Curve(zero_slope(p))
                if origin=="pooled" or t==1:
                    assert np.linalg.norm(p.b)<1e-9
                fixed = {name:op@p.g for name,op in ops.items()}
                points = []
                for s in LEVELS:
                    opt = curve.optimum(s)
                    alt = centered.optimum(s)
                    moves = dict(fixed,full=opt[0],center=alt[0])
                    trials = {}
                    for name,d in moves.items():
                        u, peak = p.match(d,s)
                        if name=="GPM":
                            assert peak<=p.ceiling(free)+1e-9
                        trials[name] = (d, u, peak, None if u is None else curve.check(u,opt,s))
                    points.append((s,opt,alt,trials))
                locked.append((seed,order,t,origin,w,p,free,points))
    return locked


def accuracy(variables, x, y, order, t):
    """Evaluate in blocks. No score is used to update a training state."""
    values = {}
    for first in range(0,len(variables),24):
        keys = list(variables)[first:first+24]
        ws = np.hstack([variables[k] for k in keys])
        past = 0.
        for j in range(t+1):
            logits = (x@ws[np.argsort(order[j])]).reshape(len(x),len(keys),10)
            acc = (np.argmax(logits,axis=2)==y[:,None]).mean(0)*100.
            if j<t:
                past += acc/t
        for i,k in enumerate(keys):
            values[k] = (float(acc[i]),float(past[i]))
    return values


def direct(x,y,w,u,order,t):
    def loss(j,v):
        return np.square(x[:,order[j]]@v-np.eye(10)[y]).sum()/len(y)
    return (loss(t,w)-loss(t,w+u),
            sum(loss(j,w+u)-loss(j,w) for j in range(t))/t)


def audit(locked,x,y):
    valid = moments(x,y)
    fronts,actions = [],[]
    last = None
    for seed,order,t,origin,w,p,free,points in locked:
        if last!=seed:
            last = seed
            print("audit",seed,flush=True)
            blocks = [permuted(valid,perm) for perm in order]
        past = tuple(np.mean([entry[k] for entry in blocks[:t]],axis=0) for k in (0,1))
        q = Geometry.at(w,blocks[t],past)
        oracle = Curve(q)
        ht, hv = p.ceiling(free), q.ceiling(free)
        base = dict(seed=seed,task=t+1,origin=origin)
        models = {"start":w}
        scalars = {}
        for s,opt,alt,trials in points:
            best = oracle.optimum(s)
            key = dict(**base,level=s)
            line = dict(**key,free=free.shape[1],slope=np.linalg.norm(p.b),max_train=p.ceiling(),
                        max_eval=oracle.ceiling,hard_train=ht,hard_eval=hv,
                        unscaled_gain=q.gain(opt[0]) if opt[0] is not None else None,
                        unscaled_old=q.cost(opt[0]) if opt[0] is not None else None)
            for prefix,problem,solution in (("train",p,opt), ("zero",zero_slope(p),alt), ("eval",q,best)):
                v,mu,err = solution
                line[prefix+"_minimum"] = problem.cost(v) if v is not None else None
                line[prefix+"_gain"] = problem.gain(v) if v is not None else None
                line[prefix+"_price"] = mu
                line[prefix+"_kkt"] = err
            fronts.append(line)
            for name,(d,u,peak,error) in trials.items():
                v, reach = q.match(d,s)
                if name=="GPM":
                    assert reach<=hv+1.e-9
                if v is not None:
                    assert best[0] is not None
                if u is not None:
                    models[s,name,"raw"] = w+u
                if v is not None:
                    models[s,name,"same"] = w+v
                r = dict(**key,rule=name,train_limit=peak,eval_limit=reach,
                         train_hit=int(u is not None),eval_hit=int(v is not None),
                         pred_gain=p.gain(u) if u is not None else None,
                         pred_old=p.cost(u) if u is not None else None,
                         no_slope=inner(u,p.h@u) if u is not None else None,
                         distance2=inner(u,u) if u is not None else None,
                         train_identity=error,
                         raw_gain=q.gain(u) if u is not None else None,
                         raw_old=q.cost(u) if u is not None else None,
                         matched_gain=q.gain(v) if v is not None else None,
                         matched_old=q.cost(v) if v is not None else None,
                         eval_identity=oracle.check(v,best,s) if v is not None else None,
                         extra=q.cost(v)-q.cost(best[0]) if v is not None else None,
                         direct_error=None)
                if name=="full" and s==.02 and v is not None:
                    a,b = direct(x,y,w,v,order,t)
                    r["direct_error"] = max(abs(a-q.gain(v)),abs(b-q.cost(v)))
                    assert r["direct_error"]<1.e-9
                scalars[s,name] = r
        acc = accuracy(models,x,y,order,t)
        for (s,name),r in scalars.items():
            r["start_new_pct"],r["start_old_pct"] = acc["start"]
            for code in ("raw","same"):
                new,old = acc.get((s,name,code),(None,None))
                r[code+"_new_pct"] = new
                r[code+"_old_pct"] = old
            actions.append(r)
    return fronts,actions


def main():
    start = monotonic()
    x,y,v,vy = images()
    train = moments(x,y)
    locked = forecast(train)
    print("locked",len(locked),round(monotonic()-start,3),flush=True)
    fronts,actions = audit(locked,v,vy)
    assert len(fronts)==1728 and len(actions)==12096
    write("fronts",fronts)
    write("actions",actions)
    print("done",len(fronts),len(actions),round(monotonic()-start,2),flush=True)


if __name__=="__main__":
    main()
