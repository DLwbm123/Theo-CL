"""Multi-output linear MSE. Keep direct sums implicit and share one loss budget."""

import numpy as np
from scipy.linalg import eigh, qr, solve, svd
from scipy.optimize import brentq

from .compression import Blocks, compress, modes
from .geometry import spectral_progress


def extend_basis(basis, inputs, threshold):
    """GPM equations (5), (8), (9). Columns of R are current training inputs."""
    R = inputs.T
    energy = np.sum(R**2)
    residual = R - basis @ (basis.T @ R)
    need = np.sum(residual**2) - (1 - threshold) * energy
    if need <= 0 or basis.shape[0] == basis.shape[1]:
        return basis
    U, s, _ = svd(residual, full_matrices=False)
    k = min(np.searchsorted(np.cumsum(s*s), need) + 1, len(s),
            basis.shape[0] - basis.shape[1])
    Q = qr(np.column_stack((basis, U[:, :k])), mode="economic")[0]
    if np.sum((R - Q @ (Q.T @ R))**2) > (1 - threshold + 1e-9) * energy:
        raise ArithmeticError("missed energy threshold")
    return Q


def projected_fit(F, z, W, basis):
    """Limit of projected gradient descent on this strongly convex quadratic."""
    N = qr(basis, mode="full")[0][:, basis.shape[1]:]
    if not N.shape[1]:
        return W
    step = N @ solve(N.T @ F @ N, N.T @ (z - F @ W), assume_a="pos")
    new = W + step
    if (np.linalg.norm(basis.T @ step) > 1e-8 or
            np.linalg.norm(N.T @ (F @ new - z)) > 1e-8):
        raise ArithmeticError("infeasible or nonstationary projected solution")
    return new


def columns(history, n):
    """One block shared by all columns, or one distinct block per column."""
    if len(history) == 1:
        yield history[0], slice(None)
    elif len(history) == n:
        for j, A in enumerate(history):
            yield A, slice(j, j+1)
    else:
        raise ValueError("inconsistent output count")


def joint_step(F, g, Ms, b, R):
    """One KKT multiplier for all classes, even if the proxies differ."""
    if not np.isfinite(R) or R <= 0:
        raise ValueError("positive remaining budget required")
    parts = []
    radius2 = R
    for M, index in columns(Ms, g.shape[1]):
        lam, P = eigh(F, M)
        a = P.T @ b[:, index]
        h = lam[:, None] * a - P.T @ g[:, index]
        radius2 += np.sum(a*a)
        parts.append((P, lam[:, None], a, h))

    def residual(mu):
        return sum(np.sum((h / (lam + mu))**2) for _, lam, _, h in parts) - radius2

    mu = 0.
    if residual(0.) > 0:
        upper = 1 + np.sqrt(sum(np.sum(h*h) for _, _, _, h in parts) / radius2)
        mu = brentq(residual, 0., upper, xtol=1e-14)
    step = np.column_stack([P @ (h / (lam + mu) - a) for P, lam, a, h in parts])
    Ms_step = np.column_stack([M @ step[:, j] for M, j in columns(Ms, g.shape[1])])
    used = np.sum(step * (Ms_step + 2*b))
    if (not np.isfinite(used) or used > R + 1e-8 or
            abs(mu * (used - R)) > 1e-7 or
            np.linalg.norm(F @ step + g + mu * (Ms_step + b)) > 1e-7):
        raise ArithmeticError("failed joint KKT check")
    return step, Ms_step, float(used)


def joint_progress(Hs, memories, b, R):
    """Reduce the exact joint S-lemma problem to a single scalar search."""
    values, coefficients = [], []
    for block, j in columns(memories, b.shape[1]):
        H = Hs[0] if len(Hs) == 1 else Hs[j.start]
        lam, P = eigh(block.dense(), H)
        values.append(lam)
        # When the metric is shared, each eigenvalue occurs once per output.
        coefficients.append(np.linalg.norm(P.T @ b[:, j], axis=1))
    return spectral_progress(np.concatenate(values), np.concatenate(coefficients), R)


def encode(Hs, b, R, method, rank):
    if method == "full":
        return [Blocks.full(H) for H in Hs], "full", None
    if method not in ("top", "choose"):
        raise ValueError(method)
    factors = [modes(H, len(H)//2) for H in Hs]
    top = [compress(H, f, rank) for H, f in zip(Hs, factors)]
    if method == "top" or not np.any(b):
        return top, "top", None
    fixed = []
    for j in range(b.shape[1]):
        i = 0 if len(Hs) == 1 else j
        w = solve(Hs[i], b[:, j], assume_a="pos")
        fixed.append(compress(Hs[i], factors[i], rank, w))
    a = joint_progress(Hs, top, b, R)
    c = joint_progress(Hs, fixed, b, R)
    if c > a + 1e-9:
        return fixed, "repair", (a, c)
    return top, "top", (a, c)


def train_path(stream, method, *, count, budget, rank, threshold, ridge):
    """Every item is the current F, z and (for GPM only) sampled inputs."""
    path, diagnostics = [], []
    memory, c = [], 0.
    for i, (F, z, inputs) in enumerate(stream):
        if i == 0:
            W = np.zeros_like(z)
            path.append(W)
            b = np.zeros_like(W)
            basis = np.empty((len(W), 0))
            if method == "ewc":
                precision = np.zeros(len(W))
                weighted = np.zeros_like(W)
            W = solve(F, z, assume_a="pos")
        elif method == "current":
            W = solve(F, z, assume_a="pos")
        elif method == "gpm":
            W = projected_fit(F, z, W, basis)
        elif method == "ewc":
            W = solve(F + np.diag(precision), z + weighted, assume_a="pos")
        else:
            Ms = [block.dense() for block in memory]
            step, Ms_step, used = joint_step(F, F @ W - z, Ms, b, i*budget-c)
            W = W + step
            c += used
            b = b + Ms_step + F @ W - z
        if not np.isfinite(W).all():
            raise ArithmeticError("nonfinite model")
        path.append(W)
        constrained = method in ("full", "top", "choose")
        record = dict(after=i+1, proxy=c if constrained else None, next_memory="end",
                      protected_dim=None, rho_top=None, rho_repair=None)
        if i + 1 < count:
            if method == "gpm":
                basis = extend_basis(basis, inputs, threshold)
                record.update(protected_dim=basis.shape[1], next_memory="gpm")
            elif method == "ewc":
                half_fisher = F.diagonal() - ridge
                precision += half_fisher
                weighted += half_fisher[:, None] * W
                record.update(next_memory="ewc")
            elif constrained:
                Hs = [F] if i == 0 else [M + F for M in Ms]
                memory, name, scores = encode(Hs, b, (i+1)*budget-c, method, rank)
                record.update(next_memory=name)
                if scores:
                    record.update(rho_top=scores[0], rho_repair=scores[1])
                del Hs
                if i:
                    del Ms
            else:
                record.update(next_memory="none")
        diagnostics.append(record)
    return path, diagnostics
