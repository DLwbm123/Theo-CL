"""Separate-anchor EWC for the shared linear MSE predictor."""

import numpy as np


def fit_path(objectives, *, ridge, strength):
    """Receive training pairs (F, z) only. Past snapshots are for offline scoring."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("invalid penalty weight")
    path = []
    for F, z in objectives:
        if not path:
            path.append(np.zeros_like(z))
            if strength:
                precision = np.zeros_like(z)
                weighted_anchor = np.zeros_like(z)
        if strength:
            # L = theta'F theta - 2 z'theta + const. Both normal equations
            # and the accumulated quadratic are divided by two.
            A = F + np.diag((strength / 2) * precision)
            rhs = z + (strength / 2) * weighted_anchor
        else:
            A, rhs = F, z
        theta = np.linalg.solve(A, rhs)
        if not np.isfinite(theta).all() or np.linalg.norm(A @ theta - rhs) > 1e-10:
            raise ArithmeticError("failed to minimize penalized quadratic")
        path.append(theta)
        if strength:
            # Model Fisher for variance 1/2, averaged over current training inputs.
            fisher = 2 * (F.diagonal() - ridge)
            if np.min(fisher) < -1e-12:
                raise ValueError("negative Fisher diagonal, check ridge")
            precision += fisher
            weighted_anchor += fisher * theta
    return path
