"""All-layer CE curvature products and two-block trust regions for experiment 06."""
import numpy as np
from scipy.linalg import eigh
import torch

from .compression import compress, modes
from .geometry import spectral_progress


@torch.no_grad()
def products(X, labels, weights, omega, batch=1000):
    """Return mean gradient, GGN @ omega and both GGN block traces.

    D[n,c,o] = d logit[n,c] / d preactivation[n,o]. Contract with
    activations and directions before carrying the sum through the softmax.
    No per-example parameter Jacobian or full parameter square is allocated.
    """
    A, B, C = weights
    m = omega.shape[1]
    views = omega.split([w.numel() for w in weights])
    directions = [v.view(*w.shape, m).transpose(0, 1).reshape(w.shape[1], -1)
                  for w, v in zip(weights, views)]
    accum = [w.new_zeros((w.shape[0]*m, w.shape[1]), dtype=torch.float64)
             for w in weights]
    grad = [torch.zeros_like(w, dtype=torch.float64) for w in weights]
    trace = omega.new_zeros(3, dtype=torch.float64)
    eye = torch.eye(len(C), dtype=C.dtype, device=C.device)
    for x, y in zip(X.split(batch), labels.split(batch)):
        n = len(x)
        a = torch.relu(x @ A.T)
        z = torch.relu(a @ B.T)
        p = torch.softmax(z @ C.T, 1)
        D2 = C[None] * (z > 0)[:, None]
        D1 = (D2 @ B) * (a > 0)[:, None]
        layers = list(zip((x, a, z), (D1, D2, eye.expand(n, -1, -1))))
        jv = sum(D @ (h @ V).view(n, -1, m) for (h, D), V in zip(layers, directions))
        prob = p.unsqueeze(-1)
        cjv = prob * (jv - (prob*jv).sum(1, keepdim=True))
        for j, (h, D) in enumerate(layers):
            accum[j] += (D.transpose(1, 2) @ cjv).reshape(n, -1).T @ h
            grad[j] += ((p-y).unsqueeze(1) @ D).squeeze(1).T @ h
            dev = D - (prob*D).sum(1, keepdim=True)
            trace[j] += ((prob*dev.square()).sum((1, 2))*h.square().sum(1)).double().sum()
    Y = torch.cat([v.view(len(w), m, -1).transpose(1, 2).reshape(-1, m)
                   for v, w in zip(accum, weights)])
    return (torch.cat([v.flatten() for v in grad])/len(X), Y/len(X),
            torch.stack([trace[0], trace[1:].sum()])/len(X))


def statistics(X, labels, weights, seed, task, m=32):
    sizes = (weights[0].numel(), sum(v.numel() for v in weights[1:]))
    gen = torch.Generator(device=X.device).manual_seed(10000 + 100*seed + task)
    omega = torch.randn((sum(sizes), m), generator=gen, device=X.device, dtype=X.dtype)
    omega /= omega.norm(dim=0)
    grad, Y, trace = products(X, labels, weights, omega)
    K = omega.double().T @ Y
    vals, U = torch.linalg.eigh((K+K.T)/2)
    if vals[0] <= 0:
        raise ArithmeticError("singular probe Gram matrix")
    Z = (Y @ U) / torch.sqrt(2*vals)
    captured = torch.stack([z.square().sum() for z in Z.split(sizes)])
    tau = ((trace/2 - captured).clamp_min(0)/trace.new_tensor(sizes) + 1e-6)
    return grad/2, Z, tau.cpu().numpy(), float(2*captured.sum()/trace.sum())


class Projection:
    """One joint Euclidean projection. All tensors are fixed across a task."""
    def __init__(self, state):
        lam, P = np.linalg.eigh(state.M)
        if lam.min() <= 0 or state.slack <= 0:
            raise ArithmeticError("invalid trust region")
        b, Q = state.b.split(state.sizes), state.Q
        bc = [q.T @ h for q, h in zip(Q, b)]
        self.tail = [h - q @ x for h, q, x in zip(b, Q, bc)]
        self.P = state.b.new_tensor(P)
        self.beta = self.P.T @ torch.cat(bc)
        self.theta = state.theta
        self.Q = [q.contiguous() for q in Q]
        self.sizes, self.k = state.sizes, state.k
        self.L = state.b.new_tensor(np.r_[lam, state.tau])
        self.shifts = [v / t for v, t in zip(self.tail, state.tau)]
        self.w = self.beta/self.L[:-2]
        self.r2 = state.slack + self.beta @ self.w + sum(
            v @ w for v, w in zip(self.tail, self.shifts))
        self.grid = state.b.new_tensor(np.arange(1, 16)/16)
        self.low = self.L.min()

    def __call__(self, proposal):
        # Center the reduced coordinates and the two isotropic orthogonal tails.
        v = (proposal.double() - self.theta).split(self.sizes)
        a = [q.T @ x for q, x in zip(self.Q, v)]
        ac = torch.cat(a)
        e = self.P.T @ ac + self.w
        norms = torch.stack([(x+w).square().sum() - y.square().sum()
                             for w, x, y in zip(self.shifts, v, a)]).clamp_min(0)
        s = self.L * torch.cat([e.square(), norms])
        # 10 subdivisions into 16 intervals give a 40-bit feasible upper bracket.
        # Log coordinates keep the bracket tight for a widely spread spectrum.
        hi = torch.log1p((torch.sqrt(s.sum()/self.r2)-1).clamp_min(0)/self.low)
        lo = torch.zeros_like(hi)
        for _ in range(10):
            width = hi - lo
            trial = torch.expm1(lo + self.grid*width)
            values = (s / (1 + trial[:, None]*self.L).square()).sum(1)
            lo = lo + (width/16)*(values > self.r2).sum()
            hi = lo + width/16
        t = torch.expm1(hi)*self.L
        scale = t/(1+t)
        core = (self.P @ (scale[:-2]*e)).split(self.k)
        # Express the correction directly. A feasible proposal is unchanged.
        for dst, x, w, q, h, u, f in zip(proposal.split(self.sizes), v, self.shifts,
                                          self.Q, a, core, scale[-2:].unbind()):
            correction = f*(x+w) + q @ (u - f*h)
            dst.copy_(dst.double() - correction)


class Region:
    """The only persistent optimizer state is the anchor, b,c and a block metric."""
    def __init__(self, sizes, device, adaptive, rank=4, increment=.05):
        self.sizes = sizes
        self.adaptive, self.rank, self.increment = adaptive, rank, increment
        self.seen = self.k = 0
        self.b = torch.zeros(sum(sizes), device=device, dtype=torch.float64)
        self.Q = [self.b.new_empty((s, 0)) for s in sizes]
        self.tau = np.zeros(2)
        self.M = np.empty((0, 0))
        self.c = 0.

    @property
    def slack(self):
        return self.seen*self.increment - self.c

    def apply(self, d):
        parts = d.split(self.sizes)
        u = torch.cat([q.T @ x for q, x in zip(self.Q, parts)])
        core = self.M - np.diag(np.repeat(self.tau, self.k))
        coeff = (d.new_tensor(core) @ u).split(self.k)
        return torch.cat([t*x + q @ a for q, t, x, a in zip(self.Q, self.tau, parts, coeff)])

    def finish(self, params, stats=None):
        theta = params.double().clone()
        if self.seen:
            d = theta - self.theta
            Md = self.apply(d)
            self.c += float(d @ (Md + 2*self.b))
            if not np.isfinite(self.c) or self.slack < -1e-5:
                raise ArithmeticError(f"proxy over budget by {-self.slack}")
            self.b += Md
        if stats is None:
            return {}
        h, Z, tau, share = stats
        self.b += h
        self.theta = theta
        self.seen += 1
        old = self.M - np.diag(np.repeat(self.tau, self.k))
        self.tau += tau
        k = self.k + Z.shape[1]
        reduced, linear, tail2 = [], [], 0.
        for j, (Q, z, b) in enumerate(zip(self.Q, Z.split(self.sizes), self.b.split(self.sizes))):
            residual = z
            for _ in range(2):
                residual = residual - Q @ (Q.T @ residual)
            Q = torch.cat([Q, torch.linalg.qr(residual, mode="reduced").Q], dim=1)
            self.Q[j] = Q
            reduced.append(Q.T @ z)
            bc = Q.T @ b
            linear.append(bc)
            tail2 += float((b - Q @ bc).square().sum()) / self.tau[j]
        R = torch.cat(reduced).cpu().numpy()
        v = torch.cat(linear).cpu().numpy()
        H = R @ R.T + np.diag(np.repeat(self.tau, k))
        idx = np.r_[:self.k, k:k+self.k]
        H[np.ix_(idx, idx)] += old
        self.k = k
        factors = modes(H, k)
        center = np.linalg.solve(H, v)
        top = compress(H, factors, self.rank).dense()
        repair = compress(H, factors, self.rank, center).dense()

        def score(M):
            lam, V = eigh(M, H)
            # On both complements the generalized eigenvalue is exactly one.
            return spectral_progress(np.r_[lam, 1.], np.r_[V.T @ v, np.sqrt(tail2)], self.slack)

        a, b = score(top), score(repair)
        use = self.adaptive and b > a + 1e-9
        self.M = repair if use else top
        err = np.linalg.norm((repair-H) @ center) / max(np.linalg.norm(v), 1e-20)
        if err > 1e-7:
            raise ArithmeticError("center correction failed")
        return dict(rho_top=a, rho_repair=b, selected="repair" if use else "top",
                    center_error=err, trace_fraction=share, width=k,
                    tau_1=self.tau[0], tau_2=self.tau[1])
