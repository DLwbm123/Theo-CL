"""Cumulative changes on old layer inputs, without storing old examples."""
import torch


class Drift:
    def __init__(self, increment=.05):
        self.seen = 0
        self.increment = increment
        self.c = 0.

    @property
    def slack(self):
        return self.increment*self.seen - self.c

    def finish(self, weights, X=None):
        new = [w.double().clone() for w in weights]
        if self.seen:
            for j, (w, ref, D, b) in enumerate(zip(new, self.ref, self.D, self.b)):
                v = w - ref
                change = v @ D
                self.c += float(((change + 2*b)*v).sum())
                self.b[j] = b + change
            if not -1e-6 <= self.c <= self.increment*self.seen + 1e-5:
                raise ArithmeticError(f"layer constraint failed: {self.c}, {self.slack}")
        else:
            self.D = [w.new_zeros(w.shape[1], w.shape[1]) for w in new]
            self.b = [torch.zeros_like(w) for w in new]
        if X is None:
            return self.c
        self.ref = new
        self.seen += 1
        # Use all rows. The two factors of 1/n cancel in the energy ratio.
        h = X.double()
        for j, w in enumerate(new):
            z = h @ w.T
            energy = z.square().sum()
            if not torch.isfinite(energy) or energy <= 0:
                raise ArithmeticError("invalid activation energy")
            self.D[j] += (h.T @ h)/energy
            h = z.relu()
        return self.c


class Filter:
    """Exact projection for one constraint, optional feasible two-constraint step."""
    def __init__(self, history, weights, joint=None):
        self.h = history
        self.weights = weights
        self.joint = joint
        self.slack = history.slack
        self.bases, self.linear, vals = [], [], []
        for D, b in zip(history.D, history.b):
            L, U = torch.linalg.eigh(D)
            if L.min() < -1e-10:
                raise ArithmeticError("not a positive semidefinite moment")
            U = U.contiguous()
            vals.append(L.clamp_min(0))
            self.bases.append(U)
            self.linear.append(b @ U)
        self.sizes = [len(t) for t in vals]
        self.L = torch.cat(vals)
        self.b2 = torch.cat([b.square().sum(0) for b in self.linear])
        self.grid = torch.arange(1, 16, device=self.L.device, dtype=self.L.dtype)/16
        self.shorten = torch.zeros((), device=self.L.device, dtype=torch.int64)

    def __call__(self, flat):
        v = [(w.double()-ref) @ U for w, ref, U in zip(self.weights, self.h.ref, self.bases)]
        v2 = torch.cat([x.square().sum(0) for x in v])
        vb = torch.cat([(x*b).sum(0) for x, b in zip(v, self.linear)])
        q = v2*self.L + 2*vb
        # q(x_mu) <= ||v||^2 / mu by comparing the penalized solution to x=0.
        bound = torch.log1p(v2.sum()/self.slack)
        lo = torch.zeros_like(bound)
        hi = torch.where(q.sum() > self.slack, bound, lo)
        for _ in range(9):
            width = hi-lo
            mu = torch.expm1(lo + width*self.grid)[:, None]
            z = mu*self.L
            values = ((q - mu*(2+z)*self.b2)/(1+z).square()).sum(1)
            lo = lo + (width/16)*(values > self.slack).sum()
            hi = lo + width/16
        mu = torch.expm1(hi)
        scale = mu/(1+mu*self.L)
        for w, x, U, b, L, factor in zip(self.weights, v, self.bases, self.linear,
                                         self.L.split(self.sizes), scale.split(self.sizes)):
            correction = ((x*L + b)*factor) @ U.T
            w.copy_(w.double()-correction)

        if self.joint is None:
            return
        self.joint(flat)
        # Shortening from the feasible task start preserves the second constraint.
        d = [w.double()-ref for w, ref in zip(self.weights, self.h.ref)]
        a = sum(((x @ D)*x).sum() for x, D in zip(d, self.h.D)).clamp_min(0)
        b = sum((x*y).sum() for x, y in zip(d, self.h.b))
        root = (b*b + a*self.slack).sqrt()
        t = torch.where(b >= 0, self.slack/(root+b).clamp_min(1e-30),
                        (root-b)/a.clamp_min(1e-30))
        over = a + 2*b > self.slack
        self.shorten.add_(over.long())
        t = torch.where(over, t.clamp(0., 1.), 1.)
        for w, ref, x in zip(self.weights, self.h.ref, d):
            w.copy_(ref + t*x)
