"""Offline full-network products, for the first trained model in experiment 05."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.func import grad, jvp, vjp
import torch.nn.functional as F

from train import get_data, permutations, inputs
from run import write_json


def logits(params, X):
    a, b, c = params
    return F.linear(F.relu(F.linear(F.relu(F.linear(X, a)), b)), c)


def products(params, direction, X, y, batch=1000):
    """Multiply the full training Hessian and GGN by one fixed direction.

    No Hessian, output Jacobian or dense GGN is built. Each batch contributes
    its sum, so the last partial batch has the correct weight as well.
    """
    H = [torch.zeros_like(p) for p in params]
    G = [torch.zeros_like(p) for p in params]
    for first in range(0, len(y), batch):
        xx, yy = X[first:first+batch], y[first:first+batch]

        def model(w):
            return logits(w, xx)

        def objective(w):
            return F.cross_entropy(model(w), yy, reduction="sum")

        _, Hv = jvp(grad(objective), (params,), (direction,))
        f, Jv = jvp(model, (params,), (direction,))
        p = f.softmax(dim=1)
        CJv = p * (Jv - (p * Jv).sum(dim=1, keepdim=True))
        _, transpose = vjp(model, params)
        Gv, = transpose(CJv)
        for h, g, dh, dg in zip(H, G, Hv, Gv):
            h.add_(dh)
            g.add_(dg)
    return tuple(x/len(y) for x in H), tuple(x/len(y) for x in G)


def inner(u, v):
    return sum(float((a*b).sum()) for a, b in zip(u, v))


def audit(folder):
    torch.set_num_threads(2)
    X, y, _, _ = get_data()
    X = torch.from_numpy(inputs(X, permutations(0)[0])).double()
    y = torch.from_numpy(y).long()
    with np.load(folder/"first.npz", allow_pickle=False) as file:
        params = tuple(torch.from_numpy(file[f"arr_{i}"]).double() for i in range(3))
        head = torch.from_numpy(file["arr_3"])
    # One normalized, layer-local direction per layer. Off-diagonals probe
    # joint curvature between layers. This is a restriction, not a full spectrum.
    basis = [tuple(w / w.norm() if j == i else torch.zeros_like(w)
                   for j, w in enumerate(params)) for i in range(3)]
    H, G = np.zeros((3, 3)), np.zeros((3, 3))
    for j, v in enumerate(basis):
        Hv, Gv = products(params, v, X, y)
        H[:, j] = [inner(u, Hv) for u in basis]
        G[:, j] = [inner(u, Gv) for u in basis]
        if j == 2:
            ref = head @ v[-1].flatten()
            relative = float((Hv[-1].flatten()-ref).norm()/ref.norm())
            cross = float(Hv[0].norm())
    asym = max(np.max(np.abs(H-H.T)), np.max(np.abs(G-G.T)))
    if not relative < 1e-8 or not asym < 1e-8 or not np.linalg.eigvalsh(G).min() >= -1e-9:
        raise ArithmeticError("operator check failed")
    n = sum(w.numel() for w in params)
    result = dict(n_params=n, n_samples=len(y), dense_fp32_bytes=4*n*n,
                  source="seed 0, task 1, normalized weight direction in each layer",
                  projected_hessian=H.tolist(), projected_ggn=G.tolist(),
                  eigen_h=np.linalg.eigvalsh(H).tolist(), eigen_g=np.linalg.eigvalsh(G).tolist(),
                  head_relative_error=relative, first_layer_response_to_head=cross,
                  max_asymmetry=float(asym), torch_version=torch.__version__)
    print(result)
    write_json(folder/"probe.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
