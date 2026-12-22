"""A small single-head ReLU network and a local, dense last-layer trust region."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq


def forward(X, weights):
    A, B, C = weights
    h1 = np.maximum(X @ A.T, 0.)
    h2 = np.maximum(h1 @ B.T, 0.)
    return h1, h2, h2 @ C.T


def probabilities(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def head_statistics(X, y, weights, batch=3000):
    """Exact mean CE gradient and Hessian of the final layer (class-major order)."""
    C = weights[-1]
    d, k = C.shape[1], C.shape[0]
    grad = np.zeros(C.shape)
    H = np.zeros((k*d, k*d))
    weights = [W.astype(float) for W in weights]
    for start in range(0, len(y), batch):
        sl = slice(start, start+batch)
        _, h, logits = forward(X[sl].astype(float), weights)
        p = probabilities(logits)
        # For each example use (diag(p)-p p.T) kron (h h.T).
        V = (p[:, :, None] * h[:, None, :]).reshape(len(h), -1)
        H -= V.T @ V
        for j in range(k):
            r = slice(j*d, (j+1)*d)
            H[r, r] += (h.T * p[:, j]) @ h
        p[np.arange(len(h)), y[sl]] -= 1
        grad += p.T @ h
    return grad.ravel()/len(y), (H + H.T)/(2*len(y))


class HeadRegion:
    """State in the task-start coordinates of the shared softmax head only."""

    def __init__(self, increment=.05, damping=1e-6):
        self.increment, self.damping = increment, damping
        self.center = None
        self.c = 0.
        self.seen = 0

    def project(self, head):
        if self.center is None:
            return
        v = self.P.T @ (head.ravel()-self.center)
        R = self.seen*self.increment - self.c
        if (self.lam*v + 2*self.beta) @ v <= R:
            return

        def residual(mu):
            x = (v - mu*self.beta) / (1 + mu*self.lam)
            return (self.lam*x + 2*self.beta) @ x - R

        high = 1.
        while residual(high) > 0:
            high *= 2
            if high > 1e16:
                raise ArithmeticError("failed to bracket projection")
        mu = brentq(residual, 0., high, xtol=1e-13)
        x = (v - mu*self.beta) / (1 + mu*self.lam)
        head[:] = (self.center + self.P @ x).reshape(head.shape)

    def finish(self, head, statistics=None):
        anchor = head.ravel().astype(float)
        if self.center is None:
            H = np.zeros((len(anchor), len(anchor)))
            b = np.zeros_like(anchor)
        else:
            d = self.P.T @ (anchor-self.center)
            self.c += float((self.lam*d + 2*self.beta) @ d)
            if not np.isfinite(self.c) or self.c > self.seen*self.increment + 1e-6:
                raise ArithmeticError("head projection over budget")
            if statistics is None:
                return self.c
            H = (self.P * self.lam) @ self.P.T
            b = self.P @ (self.beta + self.lam*d)
        grad, Hess = statistics
        H += .5*Hess
        H.flat[::len(H)+1] += self.damping
        self.lam, self.P = eigh(H)
        if self.lam[0] <= 0:
            raise ArithmeticError("head metric must be positive definite")
        self.beta = self.P.T @ (b + .5*grad)
        self.center = anchor
        self.seen += 1
        return self.c


def epoch(X, y, weights, projections, projected_X, order, region, lr=.01, batch=10):
    """Project the activation side of each weight gradient, equivalent to G(I-UU')."""
    A, B, C = weights
    _, second, last = projections
    rows = np.arange(batch)
    for idx in order.reshape(-1, batch):
        x = X[idx]
        h1, h2, logits = forward(x, weights)
        d3 = probabilities(logits)
        d3[rows, y[idx]] -= 1.
        d3 *= lr / batch
        d2 = (d3 @ C) * (h2 > 0)
        d1 = (d2 @ B) * (h1 > 0)
        C -= d3.T @ (h2 if last is None else h2 @ last)
        B -= d2.T @ (h1 if second is None else h1 @ second)
        A -= d1.T @ (x if projected_X is None else projected_X[idx])
        if region is not None:
            region.project(C)
