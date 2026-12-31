"""A boundary representation for the signed slope of the two-sided surrogate."""
import math

import torch

from .budget import Budget, product


def basis(side):
    # The stored eigenvectors are scaled. Zero columns carry no direction.
    a = side[0].double()
    n = torch.linalg.vector_norm(a, dim=0)
    return a / torch.where(n > 0, n, torch.ones_like(n))


def factorize(pair, inherited):
    left, right = map(basis, pair)
    return (left.T @ inherited.double() @ right).float().contiguous()


def restore(pair, z):
    left, right = map(basis, pair)
    return (left @ z.double() @ right.T).float()


class Boundary(Budget):
    """Same filter, write ranks and reader as C. Pack only between tasks."""

    def __init__(self, profile, log):
        assert profile in ("C", "D", "P")
        super().__init__("D" if profile == "D" else "C", self._stats)
        self.profile = profile
        self.log = log
        self.packed = None

    def _stats(self, row):
        self.record = row

    @torch.no_grad()
    def update(self, model, x, t):
        assert self.packed is None
        prev = self.blocks
        ranks = super().update(model, x, t)
        rec = self.record
        rec["active_bytes"] = rec["history_bytes"]
        rec.update(coefficient_bytes=0, removed_bytes=0, projected_sq=0.,
                   inherited_sq=0., error_sq=0., response_error=0.)
        if self.profile != "C":
            small, sides = [], []
            for j, (w, (left, right, b)) in enumerate(zip(model.weights(), self.blocks, strict=True)):
                pair = (left, right)
                w = w.flatten(1)
                rec["removed_bytes"] += b.untyped_storage().nbytes()
                rec["history_bytes"] -= b.untyped_storage().nbytes()
                z = None
                if self.profile == "P" and t:
                    h = product(prev[j][:2], w) - prev[j][2]
                    z = factorize(pair, h)
                    nbytes = z.untyped_storage().nbytes()
                    assert nbytes == 4 * left[0].shape[1] * right[0].shape[1]
                    rec["coefficient_bytes"] += nbytes
                    rec["history_bytes"] += nbytes
                    approx = restore(pair, z)
                    diff = (h.double() - approx.double())
                    rec["inherited_sq"] += h.double().square().sum().item()
                    rec["projected_sq"] += approx.double().square().sum().item()
                    rec["error_sq"] += diff.square().sum().item()
                    # A record of response lost inside the stored product subspace.
                    rec["response_error"] += factorize(pair, diff).double().square().sum().item()
                sides.append(pair)
                small.append(z)
            self.blocks = sides
            self.packed = small
            assert rec["removed_bytes"] == 25_997_312
            held = [v for side in sides for p in side for v in p]
            held += [v for v in small if v is not None]
            assert self.single.size() + sum(v.untyped_storage().nbytes() for v in held) == rec["history_bytes"]
            if self.profile == "P":
                total = rec["inherited_sq"]
                if not math.isclose(total, rec["inherited"]**2, rel_tol=2.e-5, abs_tol=1.e-15):
                    raise ArithmeticError("old gradient mismatch")
                if abs(total-rec["projected_sq"]-rec["error_sq"]) > 2.e-5*total+1.e-15:
                    raise ArithmeticError("projection energy mismatch")
                if rec["response_error"] > 1.e-10*total+1.e-15:
                    raise ArithmeticError("retained response mismatch")
        self.log.append(rec)
        return ranks

    @torch.no_grad()
    def activate(self, model):
        # The incoming model is still at the boundary. Rebuild the linear term
        # before the first update. No old samples or saved model copy are used.
        if self.packed is None:
            assert self.profile == "C"
            return
        blocks = []
        for w, pair, z in zip(model.weights(), self.blocks, self.packed, strict=True):
            b = product(pair, w.flatten(1))
            if z is not None:
                b.sub_(restore(pair, z))
            blocks.append((*pair, b))
        self.blocks, self.packed = blocks, None
        assert self.size() == self.record["active_bytes"]
