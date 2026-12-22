"""Independent, optional radial-distance check. Multistart is not a proof."""

import unittest

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize

from theo_cl import progress
from theo_cl.compression import compress, modes


class RadialTest(unittest.TestCase):
    def test_multistart(self):
        rng = np.random.default_rng(874)
        errors = []
        for i in range(80):
            X = rng.normal(size=(8, 6))
            H = X.T @ X + .3 * np.eye(6)
            b = rng.normal(size=6)
            R = 10. ** rng.uniform(-2, 2)
            w = np.linalg.solve(H, b)
            M = compress(H, modes(H, 3), 1, w if i % 2 else None).dense()

            def ratio(v):
                u = v / np.linalg.norm(v)
                z = b @ u
                return ((np.hypot(z, np.sqrt(R * (u@H@u))) + z) /
                        (np.hypot(z, np.sqrt(R * (u@M@u))) + z))

            axis = eigh(M, H)[1][:, -1]
            starts = [axis, -axis, -w, *rng.normal(size=(5, 6))]
            best = min(minimize(ratio, v/np.linalg.norm(v), method="BFGS", tol=1e-8).fun
                       for v in starts)
            errors.append(abs(best-progress(H, M, b, R)))
        print("80 direct radial checks: max", max(errors), "median", np.median(errors))
        self.assertLess(max(errors), 1e-6)
