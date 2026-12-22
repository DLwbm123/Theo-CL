import unittest
import numpy as np
from scipy.linalg import block_diag

from theo_cl.compression import compress, modes
from theo_cl.geometry import progress, trust_minimize
from theo_cl.matrix import extend_basis, joint_step, joint_progress, projected_fit, train_path


class MatrixTests(unittest.TestCase):
    def test_joint_solution_and_progress(self):
        rng = np.random.default_rng(411)
        X = rng.normal(size=(32, 12))
        Y = rng.normal(size=(32, 3))
        F = X.T @ X / 32 + .002*np.eye(12)
        Hs = [F + np.diag(rng.random(12)) for _ in range(3)]
        g, b = rng.normal(size=(2, 12, 3))
        for matrices in (Hs[:1], Hs):
            blocks = [compress(H, modes(H, 6), 2) for H in matrices]
            Ms = [v.dense() for v in blocks]
            H, M = (block_diag(*(q if len(q) == 3 else q*3)) for q in (matrices, Ms))
            x, _, _ = joint_step(F, g, Ms, b, .05)
            expected = trust_minimize(np.kron(np.eye(3), F), g.T.ravel(), M, b.T.ravel(), .05)
            np.testing.assert_allclose(x.T.ravel(), expected, atol=1e-10, rtol=1e-10)
            self.assertAlmostEqual(progress(H, M, b.T.ravel(), .05),
                                   joint_progress(matrices, blocks, b, .05), places=9)
        Z = rng.normal(size=(12, 3))
        reg = np.sum((X@Z-Y)**2)/32 + .002*np.sum(Z**2)
        self.assertAlmostEqual(reg, np.sum(Z*(F@Z-2*X.T@Y/32)) + np.sum(Y**2)/32)

    def test_projection_equivalence(self):
        rng = np.random.default_rng(812)
        X = rng.normal(size=(40, 12))
        F = X.T @ X / len(X) + .2 * np.eye(12)
        Z, W = rng.normal(size=(2, 12, 3))
        Q = extend_basis(np.empty((12, 0)), X[:6], .95)
        Q = extend_basis(Q, X[6:10], .95)
        estimate = W.copy()
        for _ in range(300):
            gradient = F @ estimate - Z
            estimate -= .3*(gradient-Q@(Q.T@gradient))
        np.testing.assert_allclose(projected_fit(F, Z, W, Q), estimate, atol=1e-9)
        full = np.eye(12)
        np.testing.assert_allclose(projected_fit(F, Z, W, full), W)

    def test_exact_history(self):
        rng = np.random.default_rng(991)
        pairs = []
        for _ in range(5):
            X = rng.normal(size=(24, 16))
            pairs.append((X.T@X/24 + .002*np.eye(16), rng.normal(size=(16, 3)), None))
        path, records = train_path(pairs, "full", count=5, rank=2, budget=.05,
                                   threshold=.95, ridge=.002)
        for t, r in enumerate(records, 1):
            old = 0.
            for j, (F, z, _) in enumerate(pairs[:t-1]):
                u = path[t]-path[j+1]
                old += np.sum(u*(F@u + 2*(F@path[j+1]-z)))
            self.assertAlmostEqual(r["proxy"], old, places=9)
