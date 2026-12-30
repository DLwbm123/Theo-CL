"""Trace-preserving spectra under a global storage cap for predictive correction."""
from math import isfinite

import numpy as np
import torch

from .shared import Shared
from .vision import patch_rows, sensitivities

# Dimension order within each layer is output, input.
DIMS = (64,48,128,576,256,512,2048,1024,2048,2048)
UNIFORM = tuple(min(125,n-1) for n in DIMS)
LIMIT = sum(n*r for n,r in zip(DIMS,UNIFORM))
BASE_BYTES = 37_683_936
CAP = BASE_BYTES + 4*(LIMIT+len(DIMS))


def energy(values):
    """Fraction of squared Frobenius norm left after replacing a tail by its mean."""
    squares = values**2
    tail = np.cumsum(values[::-1])[::-1]
    head = np.r_[0.,np.cumsum(squares)[:-1]]
    kept = head + tail**2 / np.arange(len(values),0,-1)
    ratio = np.maximum.accumulate(np.minimum(kept/squares.sum(),1.))
    ratio[-1] = 1.
    return ratio


def error2(curves, ranks):
    return max(max(0.,1.-curves[i][ranks[i]]*curves[i+1][ranks[i+1]])
               for i in range(0,len(curves),2))


def allocate(curves, budget):
    """Minimize the largest relative squared product error to bisection precision."""
    def needed(bound):
        ranks, cost = [], 0
        for a,b in zip(curves[::2],curves[1::2],strict=True):
            # For each left rank, take the cheapest feasible right rank.
            index = np.searchsorted(b, (1.-bound)/a)
            costs = len(a)*np.arange(len(a)) + len(b)*index
            costs[index==len(b)] = budget+1
            r = int(costs.argmin())
            cost += int(costs[r])
            if cost>budget:
                return None
            ranks.extend((r,int(index[r])))
        return tuple(ranks)

    low,high = 0.,1.
    for _ in range(52):
        mid = .5*(low+high)
        if needed(mid) is None:
            low = mid
        else:
            high = mid
    ranks = needed(high)
    assert ranks is not None and error2(curves,ranks) <= high+1.e-12
    return ranks


def spectrum(matrix, mass):
    """Symmetrize, remove roundoff-size negative eigenvalues and restore the trace."""
    a = ((matrix+matrix.T)*.5).cpu().numpy()
    lam, q = np.linalg.eigh(a)
    if not np.isfinite(lam).all() or lam[-1]<=0. or lam[0] < -1.e-5*lam[-1]:
        raise ArithmeticError("invalid predictive spectrum")
    lam = lam[::-1].clip(min=0.)
    lam *= mass / lam.sum()
    return lam, q[:,::-1]


def compress(spec, rank, like):
    values, vectors = spec
    floor = values[rank:].mean()
    basis = vectors[:,:rank] * np.sqrt((values[:rank]-floor).clip(min=0.))
    return (torch.tensor(np.ascontiguousarray(basis),device=like.device,dtype=like.dtype),
            like.new_tensor(floor))


def materialize(side):
    x, level = side
    u = x.double()
    y = u @ u.T
    y.diagonal().add_(level.double())
    return y


def trace(side):
    x, level = side
    return x.square().sum()+x.shape[0]*level


def product(pair, w):
    (u,a),(v,b) = pair
    right = (w @ v) @ v.T + b*w
    return (u @ (u.T @ right) + a*right) / trace(pair[0])


def affine(previous, pair, w, recenter):
    current = product(pair,w)
    inherited = (torch.zeros_like(w) if previous is None
                 else product(previous[:2],w)-previous[2])
    linear = current if recenter else current-inherited
    check = current-linear-inherited
    norms = torch.stack([x.double().square().sum() for x in (current,inherited,check)])
    return linear,norms


class Budget:
    def __init__(self, mode, report, *, reserve=0):
        if mode not in ("C","U","D"):
            raise ValueError("invalid profile")
        if not 0 <= reserve < LIMIT or (reserve and mode != "C"):
            raise ValueError("invalid spectral reserve")
        self.limit = LIMIT-reserve
        self.arm = "joint2"
        self.mode = mode
        self.report = report
        self.single = Shared(False,self.record_map)
        self.maps = self.single.maps
        self.blocks = []
        self.count = 0

    def record_map(self,row):
        self.residual = row["inverse_rms"]

    def increments(self,R,S):
        """Raw partial traces before merging with earlier tasks."""
        return R*S.trace(), S*R.trace()

    def size(self):
        arrays = [x for left,right,b in self.blocks for x in (*left,*right,b)]
        return self.single.size()+sum(v.untyped_storage().nbytes() for v in arrays)

    @torch.no_grad()
    def update(self, model, x, t):
        if t!=self.count:
            raise RuntimeError("invalid task order")
        # Use exactly the single-step map update from study 33.
        self.single.update(model,x,t)
        taps = []
        with torch.enable_grad():
            logits = model(x,t,capture=taps)
            out = sensitivities(logits,taps)
        old = self.blocks or [None]*len(taps)
        spectra, mass = [], []
        for j, (prior,(feature,_),R) in enumerate(zip(old,taps,out,strict=True)):
            a = patch_rows(feature,j).double()
            S = (a.T @ a)/len(a)
            R = R.double()
            left,right = self.increments(R,S)
            if prior is not None:
                left.add_(materialize(prior[0]))
                right.add_(materialize(prior[1]))
            z = float((left.trace()+right.trace())*.5)
            if not isfinite(z) or z<=0.:
                raise ArithmeticError("invalid mass")
            mass.append(z)
            spectra.extend([spectrum(left,z),spectrum(right,z)])
        assert tuple(len(q) for q,_ in spectra)==DIMS
        curves = [energy(q) for q,_ in spectra]
        optimal = allocate(curves,self.limit)
        ranks = UNIFORM if self.mode=="U" else optimal
        best,uniform = error2(curves,optimal),error2(curves,UNIFORM)
        if self.limit==LIMIT and best>uniform+1.e-11:
            raise ArithmeticError("feasible comparison violated")
        blocks,stats,checks = [],[],[]
        for j,(w,prior) in enumerate(zip(model.weights(),old,strict=True)):
            pair = tuple(compress(spectra[k],ranks[k],w) for k in (2*j,2*j+1))
            b,v = affine(prior,pair,w.flatten(1),self.mode=="D")
            blocks.append((*pair,b))
            stats.append(v)
            checks.extend([(trace(side)/mass[j]-1.).abs() for side in pair])
        scale,baseline,jump = torch.stack(stats).sum(0).sqrt().tolist()
        trace_error = max(torch.stack(checks).tolist())
        if not all(isfinite(x) for x in (scale,baseline,jump,trace_error)) or trace_error>1.e-5:
            raise ArithmeticError("invalid write")
        if self.mode!="D" and jump>2.e-6*(scale+baseline):
            raise ArithmeticError("non-continuous boundary")
        if self.mode=="D" and jump!=baseline:
            raise ArithmeticError("incorrect reset")
        self.blocks = blocks
        self.count += 1
        size = self.size()
        if (size!=BASE_BYTES+4*(len(DIMS)+sum(n*r for n,r in zip(DIMS,ranks)))
                or size>CAP-4*(LIMIT-self.limit)):
            raise ArithmeticError("resident bytes")
        self.report(dict(after=self.count,history_bytes=size,inverse_rms=self.residual,
                         trace_error=trace_error,scale=scale,inherited=baseline,jump=jump,
                         error_opt=best**.5,error_uniform=uniform**.5,
                         **{f"rank_{i}":r for i,r in enumerate(ranks)}))
        return []

    @torch.no_grad()
    def gradient(self, model, vector, anchored):
        out = torch.empty_like(vector,dtype=torch.float32)
        for dst,x,item in zip(model.layers(out),model.layers(vector.float()),self.blocks,strict=True):
            y = product(item[:2],x.flatten(1))
            if anchored:
                y.sub_(item[2])
            dst.copy_(y.view_as(dst))
        return (out/self.count).double()
