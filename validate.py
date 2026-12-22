"""Numerical preflight for the matched-sample controls and step counters."""
import numpy as np
import torch
from theo_cl.factors import extend_covariance, scaled_importance, Matched
from theo_cl.matrix import extend_basis
from theo_cl.drift import Drift, Filter
from theo_cl.intervention import Instrument, permute_within_windows


def test():
    rng = np.random.default_rng(111)
    Q = np.empty((20, 0))
    for _ in range(2):
        H = rng.normal(size=(10, 20))
        U = extend_covariance(Q, H.T @ H, .90)
        B = extend_basis(Q, H, .90)
        np.testing.assert_allclose(U @ U.T, B @ B.T, atol=1e-10)
        old = np.linspace(0, .7, Q.shape[1])
        P = Q @ Q.T
        L, s, _ = np.linalg.svd(P @ H.T, full_matrices=False)
        previous = np.sqrt(((Q.T @ L)**2) @ (s*s))
        residual = np.linalg.svd((np.eye(20)-P) @ H.T, compute_uv=False)
        sigma = np.r_[previous, residual[:B.shape[1]-len(old)]]
        expected = 4*sigma/(3*sigma+max(sigma))
        expected[:len(old)] += old
        np.testing.assert_allclose(scaled_importance(B, old, H), np.minimum(expected, 1), atol=1e-10)
        Q = B
    torch.manual_seed(80)
    flat = torch.randn(78, device="cuda")
    def views(x):
        return [a.view(*s) for a,s in zip(x.split([42,24,12]), ((6,7),(4,6),(3,4)))]
    W = views(flat)
    X = torch.randn((150, 7), device="cuda")
    initial = flat.clone()
    for method in ("ridge","scaled","path","truncated","multi","all_hard"):
        hist = Matched(method, W)
        hist.append(W, X)
        if method=="ridge":
            for m, D, threshold in zip(hist.maps, hist.D, (.95,.99,.99)):
                A = D.cpu().numpy()
                np.testing.assert_allclose(np.trace(m @ A @ m)/np.trace(A), 1-threshold, atol=1e-8)
    h = Matched("multi", W)
    ref = Drift()
    ref.finish(W, X)
    h.append(W, X)
    for a,b in zip(h.D, ref.D):
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)
    flat.add_(.01*torch.randn_like(flat))
    h.append(W, X)
    ref.finish(W, X)
    plain = flat.clone()
    base = Filter(ref, views(plain))
    track = Instrument(h, W, 6)
    h0 = h.c
    for j in range(6):
        proposal = initial if j==0 else flat + .3*torch.randn_like(flat)
        plain.copy_(proposal)
        flat.copy_(proposal)
        base(plain)
        track(flat)
        torch.testing.assert_close(plain, flat, atol=1e-7, rtol=0.)
    stats = track.summarize(h.append(W, None)-h0)
    assert stats["beneficial"] >= 1
    print("telescoping error", abs(stats["accepted_change"]-stats["net"]))
    for method in ("cut","shuffle"):
        flat.copy_(initial)
        h = Matched(method, W)
        h.append(W, X)
        expected_mask = permute_within_windows(mask, 0, 1) if method=="shuffle" else np.zeros(100, bool)
        track = Instrument(h, W, 100, expected_mask if method=="shuffle" else None)
        def cost(values):
            return float(sum((((x-r) @ D)*(x-r)).sum()
                             for x,r,D in zip(values,h.ref,h.D)))
        for j in range(100):
            old_w = [x.double() for x in W]
            flat.copy_(initial if j%2 else initial + .03*torch.randn_like(initial))
            if method=="cut":
                projected = [w.double() - (w.double()-x) @ P
                             for w,x,P in zip(W,old_w,h.protected)]
                raw = cost([w.double() for w in W])
                expected_mask[j] = raw < cost(old_w)-1e-10 and raw < cost(projected)-1e-10
            track(flat)
        row = track.summarize(h.append(W, None))
        mask = track.mask.cpu().numpy()
        np.testing.assert_array_equal(mask, expected_mask)
        assert row["removed"] == expected_mask.sum() > 0
        print(method, int(row["removed"]))
    print("checks passed")


if __name__ == "__main__":
    test()
