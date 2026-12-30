"""Enrich the restricted correction with one direction derived in the whole trunk."""
import numpy as np
import torch

from .distance import closest, verify_direction
from .slopes import Choice, Memory


class LiftMemory(Memory):
    def inner(self):
        """Task Gram matrix of the retained gradients without reconstructing them."""
        m = self.core.count
        acc = self.factors[0][0].new_zeros((m,m),dtype=torch.double)
        for left,right in self.factors:
            def pairs(side):
                s = side.transpose(0,1).flatten(1).double()
                return s.T@s
            prod = pairs(left)*pairs(right)
            acc += prod.view(m,-1,m,left.shape[2]).sum(dim=(1,3))
        return acc.cpu().numpy()

    def mixture(self, model, weights, dst):
        """Accumulate one weighted sum of gradients via skinny matrix products."""
        alpha = dst.new_tensor(weights)
        for w,(left,right) in zip(model.layers(dst),self.factors,strict=True):
            l = (alpha[:,None,None]*left.double()).transpose(0,1).flatten(1)
            r = right.transpose(0,1).flatten(1).double()
            w.flatten(1).addmm_(l,r.T)


class Lift(Choice):
    def __init__(self):
        super().__init__(False)

    @staticmethod
    def blank():
        return dict(Choice.blank(),full_rate=0.,restricted_rate=0.,slope_error=0.,
                    expanded=0,new_component=0.,norm_h=0.)

    def augment(self, model, hist, h, u, q, U, row):
        m = hist.core.count
        b = h-h.dot(u)*u
        norm = float(b.norm())
        projections = hist.project(model,[b,u,q,*U])/m
        G = np.empty((m+2,m+2))
        G[0,0],G[-1,-1] = norm**2,1.
        G[0,-1] = G[-1,0] = -float(b.dot(q))
        G[0,1:-1] = G[1:-1,0] = projections[:,0]
        G[-1,1:-1] = G[1:-1,-1] = -projections[:,2]
        G[1:-1,1:-1] = hist.inner()/(m*m)-np.outer(projections[:,1],projections[:,1])
        weights,rate = closest(G)
        sub = np.vstack(([float(b.dot(v)) for v in U], projections[:,3:],
                         [-float(q.dot(v)) for v in U]))
        _,narrow = closest(sub@sub.T)
        if narrow>rate+1.e-6*max(norm,1.e-14):
            raise ArithmeticError("restricted slope exceeds global bound")
        row.update(full_rate=rate,restricted_rate=narrow,norm_h=norm)
        if rate<=1.e-8*max(norm,1.e-14):
            return None
        p = weights[-1]*q-b
        hist.mixture(model,-weights[1:-1]/m,p)
        p -= u.dot(p)*u
        p /= p.norm()
        dots = np.r_[float(h.dot(p)),hist.project(model,[p])[:,0]/m,
                     float(u.dot(p)),float(q.dot(p))]
        row["slope_error"] = verify_direction(dots,rate,norm)
        for _ in range(2):
            for v in (u,*U):
                p -= v.dot(p)*v
        size = float(p.norm())
        row["new_component"] = size
        if size<1.e-8:
            return None
        row["expanded"] = 1
        return p/size
