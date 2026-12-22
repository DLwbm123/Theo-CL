import unittest
import numpy as np
from theo_cl.geometry import trust_minimize
from theo_cl.network import HeadRegion, epoch, forward, head_statistics, probabilities


class NetworkChecks(unittest.TestCase):
    def test_class_blocks_and_joint_projection(self):
        rng = np.random.default_rng(14)
        X = rng.normal(size=(21, 7))
        y = rng.integers(0, 3, len(X))
        ws = [rng.normal(size=s)/3 for s in [(5, 7), (4, 5), (3, 4)]]
        g, H = head_statistics(X, y, ws, batch=5)
        _, h, a = forward(X, ws)
        expected = sum(np.kron(np.diag(p)-np.outer(p, p), np.outer(z, z))
                       for z, p in zip(h, probabilities(a))) / len(X)
        np.testing.assert_allclose(H, expected, atol=1e-12)
        reg = HeadRegion(increment=.002)
        reg.finish(ws[-1], (g, H))
        v = rng.normal(size=g.shape)
        F = .5*H + 1e-6*np.eye(len(g))
        ref = trust_minimize(np.eye(len(g)), -v, F, g*.5, .002)
        head = ws[-1] + v.reshape(ws[-1].shape)
        reg.project(head)
        np.testing.assert_allclose((head-ws[-1]).ravel(), ref, atol=1e-8)

    def test_layerwise_projected_gradient(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(10, 7))
        y = rng.integers(0, 3, 10)
        base = [rng.normal(size=s)/3 for s in [(5, 7), (4, 5), (3, 4)]]
        unconstrained, projected = [[w.copy() for w in base] for _ in range(2)]
        P = []
        for w in base:
            q = np.linalg.qr(rng.normal(size=(w.shape[1], 2)))[0]
            P.append(np.eye(len(q))-q@q.T)
        epoch(X, y, unconstrained, [None]*3, None, np.arange(10), None)
        epoch(X, y, projected, P, X@P[0], np.arange(10), None)
        for init, a, b, proj in zip(base, unconstrained, projected, P):
            np.testing.assert_allclose(b-init, (a-init)@proj, atol=1e-12)
