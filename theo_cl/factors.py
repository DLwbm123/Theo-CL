"""Matched sample controls for experiments 09 and 10."""
import numpy as np
from scipy.linalg import eigh, qr
from scipy.optimize import brentq
import torch

from .drift import Drift
from .matrix import extend_basis

THRESHOLDS = (.95, .99, .99)
SOFT_ALPHA = 3.
STEP_METHODS = ("all_hard", "scaled", "ridge")
MEASURED = ("multi", "cut", "shuffle")


def extend_covariance(Q, C, threshold):
    """GPM using a sample Gram sum in input coordinates, for the full-data control."""
    I = np.eye(len(C))
    P = I - Q @ Q.T
    residual = P @ C @ P
    need = residual.trace() - (1-threshold)*C.trace()
    if need <= 0 or Q.shape[1] == len(Q):
        return Q
    lam, V = eigh((residual + residual.T)/2)
    rank = min(np.searchsorted(np.cumsum(lam[::-1]), need)+1, len(Q)-Q.shape[1])
    new = qr(np.column_stack((Q, V[:, -rank:][:, ::-1])), mode="economic")[0]
    if np.trace((I - new @ new.T) @ C) > (1-threshold+1e-9)*C.trace():
        raise ArithmeticError("insufficient protected energy")
    return new


def scaled_importance(Q, old, h, alpha=SOFT_ALPHA):
    """SGP equations 2, 7, 8, 10. Column norms also handle rank-deficient data."""
    sigma = np.linalg.norm(h @ Q, axis=0)
    if sigma.size == 0 or sigma.max() <= 0:
        raise ValueError("empty spectrum")
    values = (alpha+1)*sigma/(alpha*sigma+sigma.max())
    values[:len(old)] += old
    return np.minimum(values, 1.)


def calibrate(C, threshold):
    """Set the per-layer coefficient once, from the first task alone."""
    lam = eigh(C, eigvals_only=True).clip(min=0)
    def gap(scale):
        return np.sum(lam/(1+scale*lam)**2)/lam.sum() - (1-threshold)
    high = 1.
    while gap(high) > 0:
        high *= 2
        if high > 1e24:
            raise ArithmeticError("cannot calibrate single-step filter")
    return brentq(gap, 0., high)


class Matched(Drift):
    """Same recentering as experiment 08. Each branch writes its own moments."""
    def __init__(self, method, weights):
        super().__init__()
        self.method = method
        self.basis = [np.empty((w.shape[1], 0)) for w in weights]
        self.importance = [np.zeros(0) for _ in weights]
        self.coefficients = [None for _ in weights]
        self.maps = None
        self.protected = []

    def append(self, weights, X):
        if self.method not in STEP_METHODS:
            super().finish(weights)
            if X is None:
                return self.c
            if self.method == "path":
                for b in self.b:
                    b.zero_()
            self.ref = [w.double().clone() for w in weights]
        else:
            if X is None:
                return None
            if not self.seen:
                self.D = [w.new_zeros(w.shape[1], w.shape[1], dtype=torch.float64)
                          for w in weights]
            self.maps = []
        self.seen += 1
        self.protected = []
        h = X if self.method in ("all_hard", "scaled") else X.double()
        for j, (W, threshold) in enumerate(zip(weights, THRESHOLDS)):
            z = h @ W.to(h.dtype).T
            moment = h.double().T @ h.double()
            if self.method != "ridge":
                old = self.basis[j]
                if self.method == "all_hard":
                    Q = extend_covariance(old, moment.cpu().numpy(), threshold)
                else:
                    H = h.double().cpu().numpy()
                    Q = extend_basis(old, H, threshold)
                self.basis[j] = Q
                if self.method == "scaled":
                    # QR preserves the earlier columns up to signs. Importance is
                    # attached to individual directions, not just their span.
                    if old.size and np.min(np.abs((old*Q[:, :old.shape[1]]).sum(0))) < 1-1e-8:
                        raise ArithmeticError("old basis rotated")
                    importance = scaled_importance(Q, self.importance[j], H)
                    self.importance[j] = importance
                    self.maps.append(np.eye(len(Q))-(Q*importance) @ Q.T)
                elif self.method == "all_hard":
                    self.maps.append(np.eye(len(Q))-Q @ Q.T)
                else:
                    P = moment.new_tensor(Q @ Q.T)
                    self.protected.append(P)
                    if self.method == "truncated":
                        moment = P @ moment @ P
            if self.method not in ("scaled", "all_hard"):
                norm = z.square().sum()
                if not torch.isfinite(norm) or norm <= 0:
                    raise ArithmeticError("invalid anchor energy")
                self.D[j] += (moment+moment.T)/(2*norm)
                if self.method == "ridge":
                    A = self.D[j].cpu().numpy()
                    if self.seen == 1:
                        self.coefficients[j] = calibrate(A, threshold)
                    self.maps.append(np.linalg.inv(np.eye(len(A))+self.coefficients[j]*A))
            h = z.relu()
        return self.c if self.method not in STEP_METHODS else None
