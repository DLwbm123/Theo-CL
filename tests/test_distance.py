import unittest

import numpy as np

from theo_cl.distance import closest, verify_direction


class DirectionTest(unittest.TestCase):
    def test_restriction_can_hide_descent(self):
        # Full u-perp coordinates. The first three describe the old search.
        # Old h and q live there, but the residual has a fourth component.
        M = np.array([[1.,0.,0.,0.],[-2.,0.,0.,2.],[0.,0.,-1.,0.]])
        _,narrow = closest(M[:,:3]@M[:,:3].T)
        w,rate = closest(M@M.T)
        self.assertLess(narrow,1e-10)
        self.assertAlmostEqual(rate, np.sqrt(.5))
        p = -(w@M)/rate
        np.testing.assert_allclose(p,-np.array([1.,0.,0.,1.])/np.sqrt(2),atol=1e-9)

    def test_box_and_halfspace(self):
        rng = np.random.default_rng(621)
        for n in (3,21):
            for tasks in (1,4,9):
                for _ in range(12):
                    M = rng.normal(size=(tasks+2,n))
                    M[-1] /= np.linalg.norm(M[-1])
                    w,rate = closest(M@M.T)
                    self.assertTrue(np.all((w[1:-1]>=0)&(w[1:-1]<=1)) and w[-1]>=0)
                    if np.linalg.norm(w@M)<1e-7:
                        self.assertLess(rate,1e-6)
                        continue
                    p = -(w@M)/rate
                    dots = np.r_[M[:-1]@p,0.,-M[-1]@p]
                    verify_direction(dots,rate,np.linalg.norm(M[0]))
                    self.assertAlmostEqual(np.linalg.norm(p),1.,places=6)
