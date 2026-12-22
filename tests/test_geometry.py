import unittest

import numpy as np
from scipy.linalg import eigh

from theo_cl import min_rank, phi, progress, trust_minimize
from theo_cl.compression import compress, global_upper, modes


class GeometryTests(unittest.TestCase):
    def test_shift_reverses_preference(self):
        C = np.diag([.6, .5])
        H = np.block([[np.eye(2), C], [C, np.eye(2)]])
        b = np.array([0., 1., 0., -1.]) / np.sqrt(2)
        modes4 = modes(H, 2)
        top = compress(H, modes4, 1).dense()
        fixed = compress(H, modes4, 1, np.linalg.solve(H, b)).dense()
        at_origin = [progress(H, M, b*0, 1.) for M in (top, fixed)]
        np.testing.assert_allclose(at_origin, [1/np.sqrt(3), .5], atol=1e-10)
        shifted = [progress(H, M, b, 1.) for M in (top, fixed)]
        top_limit = ((1 + np.sqrt(2.5)) / 1.5) / ((1 + np.sqrt(1.5)) / .5)
        np.testing.assert_allclose(shifted, [top_limit, phi(4, 1/np.sqrt(3))], atol=1e-9)
        self.assertLess(shifted[0], shifted[1])
        steps = [trust_minimize(np.eye(4), 5*b, M, b, 1.) for M in (top, fixed, H)]
        drops = [-d@d - 10*b@d for d in steps]
        np.testing.assert_allclose(drops, [14.24658, 24.69694, 24.69694], atol=1e-5)
        print("\nShifted rho:", np.round(shifted, 6), "decrease:", np.round(drops, 6))

    def test_spectrum_alignment_and_certificate(self):
        rng = np.random.default_rng(721)
        worst = np.zeros(4)
        for j in range(100):
            p, m, r = 13, 6, 1 + j % 5
            X = rng.normal(size=(18, p))
            H = X.T @ X / 18 + .1 * np.eye(p)
            b = rng.normal(size=p)
            w = np.linalg.solve(H, b)
            factors = modes(H, m)
            s = factors[1]
            top = compress(H, factors, r).dense()
            M = compress(H, factors, r, w).dense()
            target = np.ones(p)
            target[:m-r] = (1+s[r:]) / (1-s[r:])
            spectrum = eigh(top, H, eigvals_only=True)[::-1]
            vals, vec = eigh(M, H)
            k = vals[-1]
            self.assertLessEqual(np.linalg.matrix_rank(M[:m, m:], tol=1e-10), r)
            self.assertLessEqual(k, (1+s[r-1])/(1-s[r-1]) + 1e-10)
            self.assertGreaterEqual(k, target[0] - 1e-10)
            R = 10. ** rng.uniform(-2, 2)
            chi = np.sqrt(R / (R + b @ w))
            rho = phi(k, chi)
            self.assertAlmostEqual(progress(H, M, b, R), rho, delta=1e-8)
            self.assertLessEqual(progress(H, top, b, R), phi(target[0], chi) + 1e-8)
            tau = k * rho**2
            cross = ((tau-rho)*b)[:, None]
            cert = np.block([[tau*H - rho**2*M, cross],
                             [cross.T, np.array([[(1-tau)*R]])]])
            t = (1-rho)/(rho*(k-1))
            x = (t-1)*w + np.sqrt(max(0., R + (1-t**2)*(b@w))) * vec[:, -1]
            errors = [np.max(abs(spectrum-target)), np.linalg.norm(M@w-b),
                      max(0., -np.linalg.eigvalsh(cert)[0], 1-vals[0]),
                      max(abs(x@H@x+2*b@x-R), abs(rho**2*(x@M@x)+2*rho*b@x-R))]
            worst = np.maximum(worst, errors)
        print("\n100 SPD cases [spectrum, center, PSD, tangency]:", worst)
        self.assertLess(max(worst), 1e-8)

    def test_extreme_ranks_and_boundaries(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(10, 7))
        H = X.T @ X + np.eye(7)
        b = rng.normal(size=7)
        for split in (2, 5):
            f = modes(H, split)
            full = compress(H, f, 2, b).dense()
            np.testing.assert_allclose(full, H, atol=1e-12)
            k0 = (1+f[1][0])/(1-f[1][0])
            block = compress(H, f, 0, b).dense()
            self.assertAlmostEqual(progress(H, block, 0*b, 1), k0**-.5)
        self.assertEqual(min_rank([.9, .5, .04], .5), 1)
        self.assertEqual(min_rank([.9, .5, 0.], 1.), 2)
        one = global_upper(H, 1)
        self.assertEqual(one.nbytes, 8)
        self.assertGreaterEqual(np.linalg.eigvalsh(one.dense()-H)[0], -1e-10)
        with self.assertRaises(ValueError):
            progress(H, H, b, 0.)
        with self.assertRaises(ValueError):
            progress(H, .9*H, b, 1.)
        np.testing.assert_allclose(trust_minimize(H, b, H, b*0, 0), np.zeros(7))
        np.testing.assert_allclose(trust_minimize(H, b, H, b, 1.), -np.linalg.solve(H, b))
