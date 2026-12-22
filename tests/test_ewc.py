import unittest
import numpy as np

from theo_cl.ewc import fit_path
from theo_cl.online import History, Policy


class FisherTest(unittest.TestCase):
    def test_explicit_anchor_penalties(self):
        # Reference uses explicit input moments and every historical anchor.
        rng = np.random.default_rng(37)
        ridge, p = .002, 64
        objectives, diagonals = [], []
        for n in (41, 48, 53, 37, 45):
            X = rng.normal(size=(n, p)) / 16.
            y = rng.choice([-1., 1.], size=n)
            objectives.append((X.T @ X / n + ridge*np.eye(p), X.T @ y / n))
            diagonals.append(2*np.mean(X**2, axis=0))
        start = History.start(p, Policy("top", 32, 4, .05))
        first = start.fit(*objectives[0]).theta
        for weight in (0., 1.):
            path = fit_path(iter(objectives), ridge=ridge, strength=weight)
            np.testing.assert_allclose(path[0], start.theta)
            np.testing.assert_allclose(path[1], first, atol=1e-12)
            for i, (F, z) in enumerate(objectives):
                theta = path[i + 1]
                grad = 2*(F @ theta - z)
                for j in range(i):
                    grad += weight * diagonals[j] * (theta - path[j+1])
                self.assertLess(np.linalg.norm(grad), 1e-11)
