"""Shared five-layer task-incremental model, samples and layer summaries."""
from pathlib import Path
import pickle

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .factors import calibrate


def batches(root, seed, test=False, *, class_order=None):
    """Read the local, trusted CIFAR-100 Python distribution. No downloader."""
    with (Path(root)/("test" if test else "train")).open("rb") as src:
        raw = pickle.load(src, encoding="bytes")
    y = np.array(raw[b"fine_labels"], dtype=np.int64)
    x = raw[b"data"]
    n = 10000 if test else 50000
    if x.shape != (n, 3072) or x.dtype != np.uint8 or not np.all(np.bincount(y, minlength=100) == n//100):
        raise ValueError("unexpected dataset")
    if class_order is not None:
        order = np.asarray(class_order)
        if (order.shape != (100,) or not np.issubdtype(order.dtype, np.integer)
                or not np.array_equal(np.sort(order), np.arange(100))):
            raise ValueError("invalid class order")
        y = np.argsort(order)[y]
    x = torch.from_numpy(x.reshape(n,3,32,32)).to("cuda", dtype=torch.float32)/255
    x = (x-x.new_tensor([125.3,123.,113.9])[None,:,None,None]/255)/(x.new_tensor([63.,62.1,66.7])[None,:,None,None]/255)
    target = torch.as_tensor(y%10, device="cuda")
    tasks = []
    for i in range(10):
        idx = np.flatnonzero(y//10 == i)
        perm = np.random.RandomState(seed).permutation(len(idx))
        idx = torch.as_tensor(idx[perm], device="cuda")
        if test:
            tasks.append((x[idx], target[idx]))
        else:
            tasks.append(((x[idx[250:]], target[idx[250:]]), (x[idx[:250]], target[idx[:250]])))
    return tasks


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.ModuleList([nn.Conv2d(3,64,4,bias=False), nn.Conv2d(64,128,3,bias=False),
                                   nn.Conv2d(128,256,2,bias=False), nn.Linear(1024,2048,bias=False),
                                   nn.Linear(2048,2048,bias=False)])
        self.norm = nn.ModuleList([(nn.BatchNorm2d if i < 3 else nn.BatchNorm1d)(
            d, track_running_stats=False) for i,d in enumerate((64,128,256,2048,2048))])
        self.head = nn.ModuleList([nn.Linear(2048,10,bias=False) for _ in range(10)])

    def weights(self):
        return [m.weight for m in self.body]

    def flat(self):
        return torch.cat([w.detach().flatten() for w in self.weights()])

    def layers(self, vector):
        return [a.view(w.shape) for a,w in zip(vector.split([v.numel() for v in self.weights()]), self.weights())]

    @torch.no_grad()
    def assign(self, vector):
        for w, v in zip(self.weights(), self.layers(vector)):
            w.copy_(v)

    def forward(self, x, t, *, vector=None, capture=None):
        # The optional vector changes only shared kernels, not heads or BN.
        ws = self.weights() if vector is None else self.layers(vector)
        for j, (w, bn) in enumerate(zip(ws, self.norm)):
            z = F.conv2d(x,w) if j < 3 else F.linear(x,w)
            if capture is not None:
                capture.append((x, z))
                # Freeze only the statistics in the local curvature model. This
                # removes cross-example Jacobian terms from the factorization.
                dims = (0,2,3) if j < 3 else (0,)
                var, mu = torch.var_mean(z.detach(), dim=dims, unbiased=False)
                z = F.batch_norm(z, mu, var, bn.weight, bn.bias, False, 0., bn.eps)
            else:
                z = bn(z)
            x = F.dropout(F.relu(z), .2 if j < 2 else .5, self.training)
            if j < 3:
                x = F.max_pool2d(x, 2)
                if j == 2:
                    x = x.flatten(1)
        return self.head[t](x)


def patch_rows(x, j):
    if j < 3:
        return F.unfold(x[:(24,100,100)[j]], (4,3,2)[j]).transpose(1,2).flatten(0,1)
    return x


def subspace(rows, state, threshold, soft):
    """GPM rank rule from the authors' CIFAR implementation, plus SGP weights."""
    prior, importance = state
    total = np.square(rows).sum()
    if not np.isfinite(total) or total <= 0:
        raise ArithmeticError("empty history")
    if prior is None:
        _, s, V = np.linalg.svd(rows, full_matrices=False)
        k = int((np.cumsum(s**2/total) < threshold).sum())
        Q, strength = V[:k].T, s[:k]
    else:
        coords = rows @ prior
        rest = rows-coords @ prior.T
        _, s, V = np.linalg.svd(rest, full_matrices=False)
        remaining = (rest**2).sum()-(1.-threshold)*total
        k = min(prior.shape[0]-prior.shape[1], len(s), int(np.searchsorted(np.cumsum(s**2),remaining))+1) if remaining>0 else 0
        Q = np.column_stack((prior,V[:k].T))
        strength = np.r_[np.linalg.norm(coords,axis=0),s[:k]]
    if not Q.size or np.max(np.abs(Q.T @ Q-np.eye(Q.shape[1]))) > 1.e-5:
        raise ArithmeticError("subspace lost orthogonality")
    if soft:
        weights = 11.*strength/(10.*strength+strength.max())
        if importance is not None:
            weights[:len(importance)] = np.minimum(1., weights[:len(importance)]+importance)
    else:
        weights = np.ones(len(strength))
    return (Q.copy(),weights), np.eye(len(Q))-(Q*weights) @ Q.T


def sensitivities(logits, taps):
    """Predictive categorical GGN. Sum position sensitivity, average images."""
    p = logits.detach().softmax(1)
    centered = logits-(p*logits).sum(1, keepdim=True)
    values = (centered*p.sqrt()).sum(0)
    result = [z.new_zeros((z.shape[1],z.shape[1])) for x,z in taps]
    for j in range(10):
        grad = torch.autograd.grad(values[j], [z for _,z in taps], retain_graph=j<9)
        for dest, v in zip(result, grad):
            rows = v.movedim(1,-1).reshape(-1,v.shape[1])
            dest.addmm_(rows.T,rows,alpha=1./len(p))
    return result


class History:
    def __init__(self, arm):
        self.arm = arm
        self.maps = []
        self.spaces = [(None,None)]*5
        self.moments = [None]*5
        self.prices = [None]*5
        self.records = []

    @torch.no_grad()
    def update(self, model, x, t):
        if self.arm == "sgd":
            return []
        model.eval()
        taps = []
        keep = self.arm in ("turn","joint2")
        with torch.set_grad_enabled(keep):
            logits = model(x,t,capture=taps)
            R = sensitivities(logits,taps) if keep else None
        self.maps = []
        ranks, factors = [], []
        for j, ((a,_), w) in enumerate(zip(taps, model.weights())):
            rows = patch_rows(a.detach(), j)
            if self.arm in ("gpm","sgp","sgp05"):
                self.spaces[j], transform = subspace(rows.double().cpu().numpy(),self.spaces[j],
                                                     .97+.003*t,self.arm!="gpm")
                ranks.append(self.spaces[j][0].shape[1])
                self.maps.append(w.new_tensor(transform))
            else:
                B = rows.double()
                S = (B.T @ B)/len(B)
                W = w.flatten(1).double()
                energy = ((W @ S)*W).sum()
                if not torch.isfinite(energy) or energy <= 0:
                    raise ArithmeticError("bad activation energy")
                if t == 0:
                    self.moments[j] = torch.zeros_like(S)
                self.moments[j].add_(S/energy)
                if t == 0:
                    self.prices[j] = calibrate(self.moments[j].cpu().numpy(), .97)
                K = self.prices[j]*self.moments[j]
                K.diagonal().add_(1.)
                self.maps.append(torch.cholesky_inverse(torch.linalg.cholesky(K)).float())
                if keep:
                    factors.append((R[j], S.float()))
        if keep:
            self.records.append((model.flat(), factors))
        if not all(torch.isfinite(m).all() for m in self.maps):
            raise ArithmeticError("invalid map")
        return ranks

    @torch.no_grad()
    def gradient(self, model, v, anchored):
        # H v, or H v - sum_i H_i w_i / n when anchored.
        total = torch.zeros_like(v,dtype=torch.float32)
        sums = model.layers(total)
        v = v.float()
        for ref, blocks in self.records:
            for z, u, (R, S) in zip(sums, model.layers(v-ref if anchored else v), blocks):
                z.flatten(1).addmm_(R, u.flatten(1) @ S)
        return (total/len(self.records)).double()
