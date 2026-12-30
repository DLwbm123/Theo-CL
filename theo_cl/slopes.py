"""Compressed task residuals and two choices of the uncertainty set."""
import numpy as np
import torch

from .budget import Budget, CAP, DIMS
from .envelope import minimize_envelope, penalty

TOTAL_RANK = 36
RESERVE = sum(DIMS)*TOTAL_RANK


class Memory:
    """Retain only low-rank coefficients and the reduced predictive history."""
    def __init__(self, report):
        self.report = report
        self.core = Budget("C", self._record, reserve=RESERVE)
        self.maps, self.arm = self.core.maps, self.core.arm
        self.gradient = self.core.gradient
        self.factors = []

    def _record(self, row):
        self.last = row

    def size(self):
        return self.core.size()+sum(x.untyped_storage().nbytes()
                                    for pair in self.factors for x in pair)

    @torch.no_grad()
    def write(self, model, x, t, grad):
        if t!=self.core.count or not 0<=t<9 or not torch.isfinite(grad).all():
            raise ValueError("invalid boundary")
        self.core.update(model,x,t)
        rank = TOTAL_RANK//(t+1)
        layers = []
        full = kept = 0.
        for j,g in enumerate(model.layers(grad)):
            # Exact economy SVD. Copies detach the retained coefficients
            # from the full scratch arrays. Columns are ordered by energy.
            u, s, vt = np.linalg.svd(g.flatten(1).cpu().numpy(), full_matrices=False)
            full += float(s@s)
            kept += float(s[:rank]@s[:rank])
            pair = []
            for k,side in enumerate((u[:,:rank]*s[:rank], vt[:rank].T)):
                new = torch.tensor(np.ascontiguousarray(side), device=x.device,
                                   dtype=torch.float32).unsqueeze(0)
                if t:
                    new = torch.cat([self.factors[j][k][:,:,:rank],new])
                pair.append(new)
            layers.append(tuple(pair))
        self.factors = layers
        size = self.size()
        extra = size-self.core.size()
        if size>CAP or extra!=4*sum(DIMS)*(t+1)*rank:
            raise ArithmeticError("retained storage")
        self.report(dict(self.last, history_bytes=size, slope_bytes=extra, slope_rank=rank,
                         write_energy=kept/max(full,1e-30)))
        return []

    @torch.no_grad()
    def project(self, model, vectors):
        """Return the m by k products with the stored task gradients.

        Each matrix acts on the stacked right factors. No task-sized dense
        gradient is reconstructed. Double products also check rounded writes.
        """
        m = self.core.count
        cols = []
        for v in vectors:
            a = v.new_zeros(m, dtype=torch.double)
            for w,(left,right) in zip(model.layers(v),self.factors,strict=True):
                mat = w.flatten(1).double()
                factors = right.transpose(0,1).reshape(mat.shape[1],-1).double()
                product = (mat @ factors).view(len(mat),m,-1)
                a += (product*left.transpose(0,1).double()).sum(dim=(0,2))
            cols.append(a)
        values = torch.stack(cols,dim=1).cpu().numpy()
        if not np.isfinite(values).all():
            raise ArithmeticError("nonfinite slope")
        return values


class Choice:
    def __init__(self, pooled):
        self.pooled = pooled

    @staticmethod
    def blank():
        return dict(active=0,fractional=0,scale=0.,predicted=0.,penalty=0.,
                    cancellation=0.,positive=0,negative=0,robust=0.)

    def solve(self, model, history, small, U, c, row):
        from levels import RADIUS
        rows = history.project(model,U)
        coeff, info = minimize_envelope(small.b,small.K,c,rows,RADIUS,self.pooled)
        row.update({key:info[key] for key in ("active","fractional","scale")})
        row.update(predicted=penalty(rows@coeff,self.pooled)-small.decrease(coeff))
        return coeff, info

    def accept(self, model, history, step, change, row):
        slopes = history.project(model,[step])[:,0]
        cost = penalty(slopes,self.pooled)
        row.update(penalty=cost, cancellation=penalty(slopes,False)-penalty(slopes,True),
                   positive=int((slopes>0).sum()),negative=int((slopes<0).sum()),
                   robust=change+cost)
        return change+cost < 0.
