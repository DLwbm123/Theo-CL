"""One symmetric map for both minibatch updates and constrained corrections."""
from math import isfinite

import torch

from .factors import calibrate
from .vision import patch_rows


def encode(p):
    """Two opposite triangles share a square. Keep all distinct entries."""
    n = p.shape[0]
    if p.shape != (n, n) or n % 2:
        raise ValueError("expected a square matrix of even order")
    m = n // 2
    both = p[:m, :m].triu() + p[m:, m:].tril(-1)
    return both, p[:m, m:].clone(memory_format=torch.contiguous_format), p[m:, m:].diagonal().clone()


def decode(block):
    both, cross, diagonal = block
    a = both.triu() + both.triu(1).T
    lower = both.tril(-1)
    c = lower + lower.T
    c.diagonal().copy_(diagonal)
    return torch.cat((torch.cat((a, cross), 1), torch.cat((cross.T, c), 1)), 0)


class Maps:
    """Only one multiplication needs the expanded layer. No dense cache."""
    def __init__(self):
        self.blocks = []

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        return decode(self.blocks[i])


def inverse(a):
    return torch.cholesky_inverse(torch.linalg.cholesky(a))


@torch.no_grad()
def advance(previous, moment, price):
    # Compute in double, round once at the write boundary.
    eye = torch.eye(len(moment), dtype=moment.dtype, device=moment.device)
    base = eye if previous is None else inverse(previous.double())
    system = base + price * moment
    candidate = inverse(system)
    p = ((candidate + candidate.T)*.5).float()
    block = encode(p)
    check = decode(block)
    if not torch.equal(check, p):
        raise ArithmeticError("inexact symmetric packing")
    q = check.double()
    torch.linalg.cholesky(q)
    torch.linalg.cholesky((1. + 2.e-6) * eye - q)
    residual = ((system @ q - eye).square().sum() / len(q)).sqrt().item()
    if not isfinite(residual) or residual > .01:
        raise ArithmeticError(("inverse residual", residual))
    return block, residual


class Shared:
    """A primal proximal step and its minimized displacement cost."""
    def __init__(self, use_cost, report):
        self.arm = "joint2" if use_cost else "ridge"
        self.maps = Maps()
        self.center = None
        self.prices = []
        self.count = 0
        self.report = report

    def size(self):
        arrays = [x for block in self.maps.blocks for x in block]
        if self.center is not None:
            arrays.append(self.center)
        return sum(x.untyped_storage().nbytes() for x in arrays)

    @torch.no_grad()
    def update(self, model, x, t):
        if self.count != t:
            raise RuntimeError("invalid history order")
        model.eval()
        taps = []
        model(x, t, capture=taps)
        new, errors = [], []
        for j, ((features, _), w) in enumerate(zip(taps, model.weights(), strict=True)):
            a = patch_rows(features, j).double()
            covariance = (a.T @ a) / len(a)
            mat = w.flatten(1).double()
            energy = ((mat @ covariance) * mat).sum()
            if not torch.isfinite(energy) or energy <= 0:
                raise ArithmeticError("invalid activation energy")
            moment = covariance / energy
            if not t:
                self.prices.append(calibrate(moment.cpu().numpy(), .97))
            prev = self.maps[j] if t else None
            block, err = advance(prev, moment, self.prices[j])
            new.append(block)
            errors.append(err)
        self.maps.blocks = new
        if self.arm == "joint2":
            self.center = model.flat()
        self.count += 1
        self.report(dict(after=self.count, history_bytes=self.size(),
                         inverse_rms=max(errors)))
        return []

    @torch.no_grad()
    def gradient(self, model, vector, anchored):
        if self.center is None:
            raise RuntimeError("correction requires a center")
        x = vector.float()
        if anchored:
            x = x - self.center
        result = torch.empty_like(x)
        for j, (v, dest) in enumerate(zip(model.layers(x), model.layers(result), strict=True)):
            matrix = v.flatten(1)
            dest.copy_((matrix - matrix @ self.maps[j]).view_as(dest))
        return result.double()
