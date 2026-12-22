"""Geometry of one compression point. Use float64 and small SPD matrices."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, minimize_scalar


def min_rank(sigma, gamma):
    """Minimum cross rank guaranteeing gamma for all convex objectives when b=0."""
    if not 0 < gamma <= 1:
        raise ValueError("gamma must lie in (0, 1]")
    threshold = (1 - gamma**2) / (1 + gamma**2)
    return int(np.count_nonzero(np.asarray(sigma) > threshold))


def phi(kappa, chi):
    """Upper bound on rho, exact for a center-preserving majorant."""
    t = np.sqrt(kappa) * chi
    return float((1 + t) / (kappa + t))


def progress(H, M, b, slack):
    """Compute the worst progress ratio for H <= M at the same b and slack.

    For mu=tau/rho^2, maximize the larger root of the Schur-complement
    inequality. The singular endpoint is evaluated by its right limit.
    """
    if not np.isfinite(slack) or slack <= 0:
        raise ValueError("progress requires positive finite slack")
    lam, P = eigh(M, H)
    return spectral_progress(lam, P.T @ b, slack)


def spectral_progress(lam, beta, slack):
    """One joint constraint. Direct sums can concatenate their eigen-coordinates."""
    if not np.isfinite(slack) or slack <= 0:
        raise ValueError("progress requires positive finite slack")
    if lam.min() < 1 - 1e-9:
        raise ValueError("M does not dominate H")
    k = lam.max()
    if k <= 1 + 1e-12:
        return 1.0
    if not np.any(beta):
        return float(1 / np.sqrt(k))
    weights = beta**2 / slack

    def score(mu):
        if mu == k:
            below = lam < k - 1e-12 * k
            if weights[~below].sum() > 1e-20:
                return 1 / k
            q = np.sum(weights[below] / (k - lam[below]))
        else:
            q = np.sum(weights / (mu - lam))
        return (q + np.sqrt((1 + (mu - 1) * q) / mu)) / (1 + mu * q)

    opt = minimize_scalar(lambda u: -score(u), bounds=(k, k*k), method="bounded",
                          options={"xatol": 1e-12})
    if not opt.success:
        raise ArithmeticError(opt.message)
    return float(max(1 / k, score(k), -opt.fun))


def trust_minimize(F, g, M, b, slack):
    """Minimize x'Fx + 2g'x subject to x'Mx + 2b'x <= slack, F,M SPD."""
    if not np.isfinite(slack) or slack < 0:
        raise ValueError("the reference point must be feasible")
    lam, P = eigh(F, M)
    if lam[0] <= 0:
        raise ValueError("the new objective must be strictly convex")
    a = P.T @ b
    radius2 = slack + a @ a
    if radius2 == 0:
        return np.zeros_like(b, dtype=float)
    h = lam * a - P.T @ g

    def residual(mu):
        z = h / (lam + mu)
        return z @ z - radius2

    mu = 0.0
    if residual(0) > 0:
        hi = 1 + np.linalg.norm(h) / np.sqrt(radius2)
        mu = brentq(residual, 0, hi, xtol=1e-14)
    return P @ (h / (lam + mu) - a)
