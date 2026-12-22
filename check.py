"""Independent small-network numerical checks for experiment 06."""
import json
import numpy as np
from scipy.linalg import block_diag
import torch
from torch.nn import functional as F

from theo_cl.geometry import trust_minimize, progress
from theo_cl.sketch import products, statistics, Projection, Region


def check(device):
    torch.manual_seed(2026)
    torch.set_float32_matmul_precision("highest")
    shapes = ((7, 9), (6, 7), (4, 6))
    sizes = (63, 66)
    n = sum(sizes)
    x = torch.randn((41, 9), device=device, dtype=torch.float64)
    labels = F.one_hot(torch.arange(len(x), device=device) % 4, 4).double()
    w = torch.randn(n, device=device, dtype=torch.float64)*.35
    omega = torch.randn(n, 7, device=device, dtype=w.dtype)

    def unpack(w):
        return [v.view(shape) for v, shape in zip(w.split([63, 42, 24]), shapes)]

    def logits(w):
        A, B, C = unpack(w)
        return torch.relu(torch.relu(x @ A.T) @ B.T) @ C.T

    J = torch.func.jacrev(logits)(w)
    p = logits(w).softmax(1)
    G = (J.transpose(1, 2) @ (torch.diag_embed(p) - p[:, :, None]*p[:, None]) @ J).mean(0)
    g = torch.func.grad(lambda v: F.cross_entropy(logits(v), labels))(w)
    grad, Y, trace = products(x, labels, unpack(w), omega, batch=20)
    checks = {}
    for name, v, target in (("gradient", grad, g), ("products", Y, G @ omega),
                            ("traces", trace, torch.stack([G[:63, :63].trace(), G[63:, 63:].trace()]))):
        checks[name] = float((v-target).norm()/target.norm())
        torch.testing.assert_close(v, target, atol=1e-11, rtol=1e-10)
    state = Region(sizes, device, True, rank=3)
    M, b, c = np.zeros((n, n)), np.zeros(n), 0.
    checks.update(projection_abs=0., rho_abs=0., state_abs=0.)
    for t in range(2):
        stats = statistics(x, labels, unpack(w), 0, t, m=7)
        h, Z, tau, _ = stats
        H = M + (Z @ Z.T).cpu().numpy() + np.diag(np.repeat(tau, sizes))
        b += h.cpu().numpy()
        row = state.finish(w, stats)
        Q = block_diag(*(q.cpu().numpy() for q in state.Q))
        M = (Q @ (state.M-np.diag(np.repeat(state.tau, state.k))) @ Q.T
             + np.diag(np.repeat(state.tau, sizes)))
        np.testing.assert_allclose(state.b.cpu().numpy(), b, atol=1e-10)
        checks["state_abs"] = max(checks["state_abs"], abs(c-state.c))
        assert abs(c-state.c) < 1e-10
        err = abs(row["rho_"+row["selected"]] - progress(H, M, b, state.slack))
        checks["rho_abs"] = max(checks["rho_abs"], err)
        assert err < 1e-7
        project = Projection(state)
        for scale in (.00001, 1., 10.):
            proposed = (w + scale*torch.randn_like(w)).float()
            v = (proposed-w).cpu().numpy()
            exact = trust_minimize(np.eye(n), -v, M, b, state.slack)
            project(proposed)
            d = (proposed-w).cpu().numpy()
            err = float(np.max(np.abs(d-exact)))
            checks["projection_abs"] = max(checks["projection_abs"], err)
            excess = (M @ d + 2*b) @ d - state.slack
            assert err < 3e-5 and excess < 1e-5, (t, scale, err, excess)
        w = proposed.double()
        c += (M @ d + 2*b) @ d
        b += M @ d
    return checks


if __name__ == "__main__":
    print(json.dumps(check("cuda"), indent=2))
