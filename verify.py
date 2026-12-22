"""Check the cumulative activation constraint against directly stored anchors."""
import numpy as np
import torch
from scipy.linalg import block_diag

from theo_cl.geometry import trust_minimize
from theo_cl.drift import Drift, Filter


def run():
    torch.manual_seed(7)
    rand = lambda *shape: torch.randn(*shape, device="cuda", dtype=torch.float64)
    flat = rand(7*6 + 6*4 + 4*3)
    weights = [v.view(r, c) for v, (r, c) in zip(flat.split([42, 24, 12]), [(6, 7), (4, 6), (3, 4)])]
    drift = Drift()
    matrices, anchors = [], []
    for _ in range(2):
        X = rand(60, 7)
        drift.finish(weights, X)
        h = X
        parts = []
        for W in weights:
            z = h @ W.T
            D = (h.T @ h)/z.square().sum()
            parts.append(np.kron(np.eye(len(W)), D.cpu().numpy()))
            h = z.relu()
        matrices.append(block_diag(*parts))
        anchors.append(flat.cpu().numpy().copy())
        anchor = anchors[-1]
        const = sum((anchor-u) @ H @ (anchor-u) for u, H in zip(anchors, matrices))
        linear = sum(H @ (anchor-u) for u, H in zip(anchors, matrices))
        assert abs(const-drift.c) < 1e-9
        target = flat + rand(len(flat))
        v = target.cpu().numpy()-anchor
        exact = trust_minimize(np.eye(len(v)), -v, sum(matrices), linear, drift.slack)
        flat.copy_(target)
        Filter(drift, weights)(flat)
        err = abs(flat.cpu().numpy() - anchor - exact).max()
        print("max error", err)
        assert err < 1e-7

        def perturb(x):
            x.add_(10.)
        both = Filter(drift, weights, perturb)
        both(flat)
        assert both.shorten.item() == 1
        end = flat.cpu().numpy()
        actual = sum((end-u) @ H @ (end-u) for u, H in zip(anchors, matrices))
        assert abs(actual-len(matrices)*.05) < 1e-9
    drift.finish(weights)
    print("ok", drift.c)


if __name__ == "__main__":
    run()
