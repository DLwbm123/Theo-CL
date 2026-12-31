"""Exact current squared-loss constraint on the fixed trajectories of study 45."""
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from window import SEEDS, GROUPS, ip, tasks, write, unpack, check, save


def solve(h, b, f, g, s):
    # The generalized eigenvectors are orthonormal in the h metric.
    a, u = eigh(f, h)
    z, t = u.T @ b, u.T @ (g*.5)

    def point(mu):
        return (mu*t-z)/(1+mu*a[:,None])

    def gap(mu):
        x = point(mu)
        return ip(x, 2*t-a[:,None]*x)-s

    mu = 0.
    if gap(0.) < 0.:
        hi = 1.
        while gap(hi) < 0.:
            hi *= 2.
            if hi > 1.e8:
                raise ArithmeticError("infeasible or ill-conditioned")
        mu = brentq(gap, 0., hi, xtol=1.e-14)
    d = u @ point(mu)
    gain = ip(d, g-f@d)
    residual = np.max(np.abs((h+mu*f)@d+b-mu*.5*g))
    assert residual <= 1.e-7 and gain >= s-1.e-7 and abs(mu*(gain-s)) < 1.e-7
    return d, mu, gain, residual


def propose(train, seed, family):
    eye = np.eye(100)
    prev = np.zeros((100, 10))
    full = target = recent = labels = 0.
    states = dict.fromkeys(("mean","k0","k4","k10","auto","carry20"))
    s = .02
    for n,(f0,z) in enumerate(train[:-1],1):
        f = f0 + .01*eye
        full, target = full+f, target+z
        recent, labels = .5*recent+f, .5*labels+z
        w = np.linalg.solve(recent,labels)
        probes = np.random.default_rng([seed,n,4501]).standard_normal((16,100,10))
        for name,old in states.items():
            states[name], _ = write(old,prev,w,f,z,n,name,probes)
        prev = w
        if n == 1:
            continue
        h,b = full/n,(full@w-target)/n
        fc,zc = train[n]
        g = 2*(zc-fc@w)
        zero = np.zeros_like(b)
        opt,lam,_,_ = solve(h,b,fc,g,s)
        base = solve(h,zero,fc,g,s)[0]
        metric = h + lam*fc
        for name in GROUPS:
            if name in ("full", "zero"):
                p, c = h, b if name == "full" else zero
            else:
                p,c = unpack(states["k0" if name=="exact20" else name])
                if name == "exact20":
                    c = b
            d,mu,gain,kkt = solve(p,c,fc,g,s)
            flat = solve(p,zero,fc,g,s)[0]
            rec = (d-flat)-(opt-base)
            learn = flat-base
            delta = ip(d,h@d+2*b)-ip(opt,h@opt+2*b)
            recovery = ip(rec,metric@rec)
            direction = ip(learn,metric@learn)
            cross = 2*ip(rec,metric@learn)
            slack = lam*(gain-s)
            err = abs(delta-recovery-direction-cross-slack)
            assert err < 1.e-7 and delta > -1.e-7
            row = dict(seed=seed,family=family,task=n+1,arm=name,s=s,price=mu,
                       full_price=lam,train_gain=gain,kkt=kkt,extra=delta,
                       recovery=recovery,direction=direction,cross=cross,slack=slack,
                       residual=err)
            yield row,w,d


def main():
    with np.load(os.environ["DIGITS_ROOT"], allow_pickle=False) as data:
        x,y = data["x_train"], data["y_train"]
    x = x[:,4:24,4:24].reshape(-1,10,2,10,2).mean((2,4)).reshape(-1,100)/255.
    rows = []
    for seed in SEEDS:
        for family in ("perm","split"):
            training = list(tasks(x[6000:],y[6000:],seed,family))
            locked = list(propose(training,seed,family))
            rows.extend(check(locked,list(tasks(x[:6000],y[:6000],seed,family))))
        print("stage",seed,len(rows),flush=True)
    assert len(rows) == len(SEEDS)*11*len(GROUPS)
    save("actions",rows,Path(os.environ.get("RUN_DIR","outputs/46")))


if __name__ == "__main__":
    main()
