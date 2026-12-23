"""One Kronecker product per layer with explicit control of the affine term."""
from contextlib import contextmanager
from math import isfinite, sqrt

import torch

from .vision import History


def pack(x):
    i, j = torch.triu_indices(*x.shape, device=x.device)
    return x[i, j]


def unpack(data, n):
    i, j = torch.triu_indices(n, n, device=data.device)
    x = data.new_empty((n, n))
    x[i, j] = data
    x[j, i] = data
    return x


def factors(block):
    left, right, b = block
    d, n = b.shape
    L = unpack(left, d)
    M = unpack(right, n)
    return L / L.trace(), M


def apply(pair, w):
    left, right = pair
    return left @ (w @ right)


def squared(x):
    return x.double().square().sum()


@torch.no_grad()
def merge(previous, R, S, w, mode):
    """Keep both partial traces. L centers the whole surrogate on w."""
    if mode not in ("T", "A", "L"):
        raise ValueError("unknown affine profile")
    R, S = .5*(R+R.T), .5*(S+S.T)
    left, right = pack(R)*S.trace(), pack(S)*R.trace()
    if previous is not None:
        left.add_(previous[0])
        right.add_(previous[1])
    d, n = w.shape
    L, M = unpack(left, d), unpack(right, n)
    z = L.trace()
    if not (torch.isfinite(z) and z > 0 and torch.isclose(z, M.trace(), rtol=1e-5, atol=0)):
        raise ArithmeticError("inconsistent partial traces")
    current = apply((L/z, M), w)
    if previous is None:
        inherited = torch.zeros_like(w)
        direct = current
    else:
        inherited = apply(factors(previous), w) - previous[2]
        direct = previous[2] + R @ (w @ S)
    carried = current - inherited
    stats = torch.stack([squared(inherited), squared(current),
                         squared((current-carried)-inherited),
                         squared((current-direct)-inherited)])
    b = {"T": carried, "A": direct, "L": current}[mode]
    return (left, right, b), stats


class FixedHistory(History):
    def __init__(self, mode, report):
        super().__init__("joint2")
        self.mode = mode
        self.report = report
        self.blocks = []
        self.active = None
        self.count = 0

    def size(self):
        arrays = self.maps + self.moments + [v for block in self.blocks for v in block]
        return sum(v.numel()*v.element_size() for v in arrays)

    @torch.no_grad()
    def update(self, model, x, t):
        if self.count != t or self.records or self.active is not None:
            raise ValueError("out-of-order history update")
        # Reuse the unmodified filter and current-task measurement routine.
        super().update(model, x, t)
        anchor, measurements = self.records.pop()
        old = self.blocks or [None]*len(measurements)
        new, checks = [], []
        for block, (R, S), w in zip(old, measurements, model.layers(anchor), strict=True):
            item, values = merge(block, R, S, w.flatten(1), self.mode)
            new.append(item)
            checks.append(values)
        v = torch.stack(checks).sum(dim=0).tolist()
        if not all(isfinite(x) and x >= 0 for x in v):
            raise ArithmeticError("invalid merged state")
        inherited, scale, jump_t, jump_a = map(sqrt, v)
        if jump_t > 2.e-6*(scale+inherited):
            raise ArithmeticError("gradient continuity")
        self.blocks = new
        self.count += 1
        jump = {"T": jump_t, "A": jump_a, "L": inherited}[self.mode]
        self.report(dict(after=self.count, history_bytes=self.size(), inherited=inherited,
                         scale=scale, jump_t=jump_t, jump_a=jump_a,
                         jump=jump))
        return []

    @contextmanager
    def expanded(self):
        """Retain dense factors only during a single correction."""
        if self.active is not None or not self.count:
            raise RuntimeError("invalid expansion")
        self.active = [factors(b) for b in self.blocks]
        try:
            yield
        finally:
            self.active = None

    @torch.no_grad()
    def gradient(self, model, v, anchored):
        if self.active is None:
            raise RuntimeError("missing temporary factors")
        total = torch.empty_like(v, dtype=torch.float32)
        for dest, u, pair, (_, _, b) in zip(model.layers(total), model.layers(v.float()),
                                             self.active, self.blocks, strict=True):
            y = apply(pair, u.flatten(1))
            if anchored:
                y.sub_(b)
            dest.copy_(y.view_as(dest))
        return (total/self.count).double()
