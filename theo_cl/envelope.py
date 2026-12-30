"""Small convex epigraph solver. No dependence on the network or the training stream."""
import numpy as np
from scipy.optimize import lsq_linear, minimize


def penalty(values, pooled):
    values = np.asarray(values, dtype=float)
    return float(max(values.mean(), 0.) if pooled else np.maximum(values, 0.).mean())


def certificate(x, b, K, D, c):
    """A feasible dual vector gives a bound even if the active set guess is wrong.

    Linearize the smooth part at x and lower-bound the hinges by alpha @ D.
    Minimize this affine lower bound over the unit ball intersected with c'y <= 0.
    """
    v = D @ x
    g0 = b + K @ x
    active = np.abs(v) < 1e-7
    alpha = (v >= 1e-7).astype(float)
    cols = [*D[active]]
    k = len(cols)
    if c @ x > -1e-6:
        cols.append(c)
    if x @ x > 1-1e-6:
        cols.append(x)
    if k:
        # Recover hinge subgradients on the zero faces. Other multipliers are
        # used for fitting only and do not enter the certified bound.
        upper = np.r_[np.ones(k), np.full(len(cols)-k, np.inf)]
        fit = lsq_linear(np.stack(cols, axis=1), -g0-D.T@alpha,
                         bounds=(0., upper), method="bvls", tol=1e-13)
        alpha[active] = fit.x[:k].clip(0., 1.)
    g = g0 + D.T @ alpha
    support = np.linalg.norm(g - min(0., g@c)*c)
    gap = np.maximum(v, 0.).sum() - alpha@v + g@x + support
    return float(max(gap, 0.)), alpha


def minimize_envelope(b, K, c, rows, radius, pooled=False):
    """Minimize b'x + x'Kx/2 + mean([rows @ x]+) with c'x <= 0.

    If pooled, take the positive part after averaging. Return physical units
    and a dimensionless optimality gap. Use zero on uncertified solutions.
    """
    b, K, c, rows = (np.asarray(t, dtype=float) for t in (b, K, c, rows))
    n = len(b)
    if (K.shape != (n,n) or c.shape != (n,) or rows.ndim != 2 or
            rows.shape[1] != n or not len(rows) or not radius > 0 or
            not all(np.isfinite(t).all() for t in (b,K,c,rows)) or np.linalg.norm(c)<1e-12):
        raise ValueError("invalid restricted problem")
    c = c/np.linalg.norm(c)
    K = (K+K.T)*.5
    D = rows.mean(axis=0, keepdims=True) if pooled else rows/len(rows)
    scale = max(np.linalg.norm(b), radius*np.linalg.norm(K), np.linalg.norm(D), 1e-14)
    b, K, D = b/scale, radius*K/scale, D/scale
    eig = np.linalg.eigvalsh(K)[0]
    if eig < -1e-8:
        raise ArithmeticError("indefinite cost")
    m = len(D)
    mat = np.block([[-c[None,:], np.zeros((1,m))],
                    [-D, np.eye(m)],
                    [np.zeros((m,n)), np.eye(m)]])

    def objective(z):
        x = z[:n]
        return (b+.5*K@x)@x + z[n:].sum(), np.r_[b+K@x, np.ones(m)]

    constraints = [dict(type="ineq", fun=lambda z: mat@z, jac=lambda z: mat),
                   dict(type="ineq", fun=lambda z: 1-z[:n]@z[:n],
                        jac=lambda z: np.r_[-2*z[:n], np.zeros(m)])]
    result = minimize(objective, np.zeros(n+m), jac=True, constraints=constraints,
                      method="SLSQP", options=dict(maxiter=100, ftol=1e-13))
    x = result.x[:n]
    if not np.isfinite(x).all():
        raise ArithmeticError("nonfinite epigraph solution")
    x = x-max(c@x, 0.)*c
    x /= max(1., np.linalg.norm(x))
    gap, alpha = certificate(x,b,K,D,c)
    # In case of a roundoff-sized negative eigenvalue, the supporting plane
    # can overestimate by at most |eig|*diameter^2/2 in normalized units.
    gap += 2*max(-eig, 0.)
    value = float((b+.5*K@x)@x + np.maximum(D@x, 0.).sum())
    if not np.isfinite([value,gap]).all():
        raise ArithmeticError("bad certificate")
    reason = "gap" if gap>1e-5 else ("stationary" if value>=-1e-10 else "step")
    d = radius*x if reason=="step" else np.zeros(n)
    return d, dict(residual=gap, length=float(np.linalg.norm(d)), reason=reason,
                   scale=float(radius*scale), active=int((alpha>1e-6).sum()),
                   fractional=int(((alpha>1e-6)&(alpha<1-1e-6)).sum()))
