import unittest

import numpy as np

from theo_cl import History, Policy


class OnlineTests(unittest.TestCase):
    def test_accumulated_error_identity(self):
        """Recenter arbitrary nonstationary models and test away from the anchors."""
        rng = np.random.default_rng(135)
        state = History.start(7, Policy("choose", split=3, rank=1, budget=.25))
        anchors = []
        for _ in range(5):
            X = rng.normal(size=(9, 7))
            F = X.T @ X + .5 * np.eye(7)
            u = state.solve(F, rng.normal(size=7))
            h = rng.normal(size=7)
            H = state.memory.dense() + F if state.memory else F
            state = state.append(u, F, h)
            M = state.memory.dense()
            E = M - H
            self.assertGreaterEqual(np.linalg.eigvalsh(E)[0], -1e-10)
            anchors.append((state.theta, F, h, E))
            for theta in rng.normal(size=(3, 7)):
                actual, gap = 0., 0.
                for center, A, v, error in anchors:
                    d = theta - center
                    actual += d @ A @ d + 2 * v @ d
                    gap += d @ error @ d
                d = theta - state.theta
                proxy = state.c + d @ M @ d + 2 * state.b @ d
                self.assertAlmostEqual(proxy - actual, gap, delta=1e-9)

    def test_budget_is_for_cumulative_motion(self):
        state = History.start(4, Policy("choose", split=2, rank=1, budget=.25))
        state = state.fit(np.eye(4), np.zeros(4))
        # Each individual move would fit. Their sum from the task start does not.
        move = np.array([.4, 0, 0, 0])
        with self.assertRaises(ArithmeticError):
            state.append(2 * move, np.eye(4), np.zeros(4))
        projected = state.solve(np.eye(4), -2 * move)
        np.testing.assert_allclose(projected, [.5, 0, 0, 0], atol=1e-12)
