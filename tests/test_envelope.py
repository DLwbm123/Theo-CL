import itertools
import unittest

import numpy as np

from theo_cl.envelope import minimize_envelope, penalty


class EnvelopeTest(unittest.TestCase):
    def test_opposing_tasks(self):
        # The common coefficient sees zero. The other solution is on a kink.
        rows = np.array([[1.,0.,0.],[-1.,0.,0.]])
        args = ([-.4,-.2,-.1],np.eye(3),[0.,0.,1.],rows,1.)
        for pooled,target in [(False,[0.,.2,0.]), (True,[.4,.2,0.])]:
            x, info = minimize_envelope(*args,pooled=pooled)
            np.testing.assert_allclose(x,target,atol=1e-6)
            self.assertLess(info["residual"],1e-6)

    def test_zero_is_optimal(self):
        x,info = minimize_envelope([-.5,0.],np.eye(2),[0.,1.],[[.9,0.]],.03)
        self.assertEqual(info["reason"],"stationary")
        np.testing.assert_array_equal(x,[0.,0.])

    def test_dual_and_support(self):
        # Exhaustively check all coefficient vertices on small problems,
        # and compare against a feasible planar grid independent of the solver.
        rng = np.random.default_rng(274)
        angles = np.linspace(-np.pi,0.,801)
        unit = np.stack((np.cos(angles), np.sin(angles)),axis=1)
        grid = (unit[:,None,:]*np.linspace(0,1,41)[:,None]).reshape(-1,2)
        for m in (1,3,5):
            vertices = np.array(list(itertools.product([0.,1.],repeat=m)))
            for j in range(8):
                a = rng.normal(size=(2,2))
                K = a.T@a
                b = rng.normal(size=2)
                rows = rng.normal(size=(m,2))
                x,info = minimize_envelope(b,K,[0.,1.],rows,1.)
                self.assertLessEqual(info["residual"],1e-5)
                self.assertLessEqual(x[1],1e-10)
                self.assertLessEqual(np.linalg.norm(x),1+1e-10)
                v = rows@x
                self.assertAlmostEqual(penalty(v,False), max(vertices@v)/m)
                self.assertAlmostEqual(penalty(v,False)-penalty(v,True),
                                       (abs(v).sum()-abs(v.sum()))/(2*m))
                costs = grid@b+.5*((grid@K)*grid).sum(1)+np.maximum(grid@rows.T,0.).mean(1)
                self.assertLessEqual(b@x+.5*x@K@x+penalty(v,False),costs.min()+1e-6)
