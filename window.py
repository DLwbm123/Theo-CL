"""Experiment 45. Shared-readout decision diagnostics and spectral intervals."""
import csv
import math
import os
from pathlib import Path

import numpy as np


ROOT = Path(os.environ.get("RUN_DIR", "outputs/45"))
LEVELS = (.002, .02, .08)
SEEDS = range(52, 64)
GROUPS = ("full", "zero", "mean", "k0", "exact20", "carry20", "k4", "k10", "auto")
RANKS = {0: 20, 4: 15, 10: 10}


def save(name, rows, root=ROOT):
    assert rows
    root.mkdir(parents=True, exist_ok=True)
    p = root / (name + ".csv")
    with p.with_suffix(".part").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            assert all(np.isfinite(v) for v in row.values() if not isinstance(v, str))
            out.writerow(row)
    p.with_suffix(".part").replace(p)


def interval(a, rank, method):
    """Ascending positive spectrum. Return omitted interval and precision."""
    n = len(a)
    m = n - rank
    assert 0 < m <= n and np.all(a > 0) and np.all(np.diff(a) >= 0)
    # Each row corresponds to one contiguous group of m discarded modes.
    def sums(x):
        s = np.r_[0., np.cumsum(x, dtype=np.longdouble)]
        return s[m:] - s[:-m]
    if method == "M":
        j, level = 0, a[:m].mean()
    elif method == "R":
        j = int(np.argmin(a[m-1:]/a[:rank+1]))
        level = math.sqrt(a[j] * a[j+m-1])
    elif method == "K":
        # KL(N(0,A^-1) || N(0,P^-1)).
        avg = sums(1/a)/m
        j = int(np.argmin(m*np.log(avg) + sums(np.log(a))))
        level = 1. / np.mean(1/a[j:j+m])
    elif method == "D":
        j = int(np.argmin(sums(1/a) - m*m/sums(a)))
        level = a[j:j+m].mean()
    else:
        raise ValueError(method)
    return j, j+m, float(level)


def stats(x, y):
    return x.T @ x / len(x), x.T @ np.eye(10)[y] / len(x)


def tasks(x, y, seed, family):
    rng = np.random.default_rng(seed)
    if family == "perm":
        h, t = stats(x, y)
        for _ in range(10):
            p = rng.permutation(100)
            yield h[np.ix_(p, p)], t[p]
    else:
        for pair in rng.permutation(10).reshape(5, 2):
            keep = np.isin(y, pair)
            yield stats(x[keep], y[keep])


def ip(x, y):
    return float(np.vdot(x, y))


def parts(h, b, g):
    u = -np.linalg.solve(h, b)
    v = np.linalg.solve(h, g)
    v /= ip(g, v)
    return u-v*ip(g, u), v


def encode(h, b, k, rank, method="R"):
    a, vectors = np.linalg.eigh(h)
    i, j, gamma = interval(a, rank, method)
    idx = np.r_[:i, j:len(a)]
    u, gain = vectors[:, idx].copy(), a[idx] - gamma
    a[i:j] = gamma
    if k == 0:
        factors = ()
    elif k == 10:
        factors = (b.copy(),)
    else:
        # Truncate the slope in the dual norm of this candidate precision.
        root = np.sqrt(a)[:, None]
        l, s, r = np.linalg.svd((vectors.T @ b)/root, full_matrices=False)
        factors = (vectors @ (root*l[:, :k]*s[:k]), r[:k].copy())
    return gamma, u, gain, factors


def unpack(state):
    gamma, u, gain, f = state
    h = gamma*np.eye(len(u)) + (u*gain) @ u.T
    b = np.zeros((100, 10)) if not f else (f[0] if len(f) == 1 else f[0] @ f[1])
    return h, b


def price(reference, candidate, probes):
    h, b = reference
    p, c = unpack(candidate)
    total = 0.
    for g in probes:
        w, v = parts(h, b, g)
        t, u = parts(p, c, g)
        # Mean of the two signs, so the cross term cancels.
        total += ip(t-w, h@(t-w)) + .02**2*ip(u-v, h@(u-v))
    return total/len(probes)


def write(old, prev, w, f, z, n, name, probes):
    h, b = (np.zeros_like(f), np.zeros_like(z)) if old is None else unpack(old)
    b = ((n-1)*(b+h@(w-prev)) + f@w-z)/n
    h = ((n-1)*h+f)/n
    if name == "auto":
        choices = {k: encode(h, b, k, r) for k, r in RANKS.items()}
        k = min(choices, key=lambda i: price((h, b), choices[i], probes))
        state = choices[k]
    else:
        k = {"mean": 0, "carry20": 10, "k0": 0, "k4": 4, "k10": 10}[name]
        r = 20 if name == "carry20" else RANKS[k]
        state = encode(h, b, k, r, "M" if name == "mean" else "R")
    return state, k


def propose(train, seed, family):
    eye = np.eye(100)
    prev = np.zeros((100, 10))
    full = target = recent = labels = 0.
    states = dict.fromkeys(("mean", "k0", "k4", "k10", "auto", "carry20"))
    for n, (f0, z) in enumerate(train[:-1], 1):
        f = f0 + .01*eye
        full, target = full+f, target+z
        recent, labels = .5*recent+f, .5*labels+z
        w = np.linalg.solve(recent, labels)
        probes = np.random.default_rng([seed, n, 4501]).standard_normal((16, 100, 10))
        ranks = {}
        for name, old in states.items():
            states[name], ranks[name] = write(old, prev, w, f, z, n, name, probes)
        prev = w
        if n == 1:
            continue
        h, b = full/n, (full@w-target)/n
        fc, zc = train[n]
        g = 2*(zc-fc@w)
        wref, vref = parts(h, b, g)
        for name in GROUPS:
            if name in ("full", "zero"):
                p, c = h, b if name == "full" else np.zeros_like(b)
                k, r, cost = (10 if name == "full" else 0), 100, (6050 if name == "full" else 5050)
            else:
                state = states["k0" if name == "exact20" else name]
                p, c = unpack(state)
                r = state[1].shape[1]
                cost = 1 + state[1].size + state[2].size + sum(v.size for v in state[3])
                if name == "exact20":
                    c, k, cost = b, 10, cost+1000
                else:
                    k = ranks[name]
                if name not in ("exact20", "carry20"):
                    assert cost <= 2021
            u, v = parts(p, c, g)
            dw, dv = u-wref, v-vref
            for s in LEVELS:
                d, opt = u+s*v, wref+s*vref
                diff = ip(d, h@d+2*b) - ip(opt, h@opt+2*b)
                rec, cross, direction = ip(dw,h@dw), 2*s*ip(dw,h@dv), s*s*ip(dv,h@dv)
                err = abs(diff-rec-cross-direction)
                assert err < 1e-7 and abs(ip(g,d)-s) < 1e-7 and diff > -1e-7
                row = dict(seed=seed, family=family, task=n+1, arm=name, s=s, k=k, rank=r,
                           slots=cost, recovery=rec, cross=cross, direction=direction,
                           extra=diff, residual=err, predicted=ip(g,d),
                           train_gain=ip(g,d)-ip(d,fc@d))
                yield row, w, d


def check(proposals, held):
    for row, w, d in proposals:
        n = row["task"]-1
        f, z = held[n]
        h, t = (sum(x)/n for x in zip(*held[:n]))
        b = h@w-t
        alpha, beta = 2*ip(z-f@w,d), ip(d,f@d)
        disc = alpha*alpha-4*beta*row["s"]
        matched = ""
        if alpha > 0 and disc >= 0:
            u = d*(2*row["s"]/(alpha+math.sqrt(disc)))
            matched = ip(u,h@u+2*b)
            assert abs(2*ip(z-f@w,u)-ip(u,f@u)-row["s"]) < 1e-7
        row.update(eval_gain=alpha-beta, eval_old=ip(d,h@d+2*b),
                   hit=int(matched!=""), matched=matched)
        yield row


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    with np.load(os.environ["DIGITS_ROOT"], allow_pickle=False) as data:
        x, y = data["x_train"], data["y_train"]
    assert x.shape == (60000,28,28)
    x = x[:,4:24,4:24].reshape(-1,10,2,10,2).mean((2,4)).reshape(-1,100)/255.
    rows = []
    for seed in SEEDS:
        for family in ("perm", "split"):
            train = list(tasks(x[6000:],y[6000:],seed,family))
            locked = list(propose(train,seed,family))
            rows.extend(check(locked,list(tasks(x[:6000],y[:6000],seed,family))))
        print("stage",seed,len(rows),flush=True)
    assert len(rows) == len(SEEDS)*11*len(GROUPS)*len(LEVELS)
    save("actions",rows)


if __name__ == "__main__":
    main()
