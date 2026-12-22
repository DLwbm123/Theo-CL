"""One-step diagnostic at the current weights, distinct from task-start displacement."""
import numpy as np
import torch
from .drift import Filter

EPS = 1e-10
FIELDS = ("steps", "raw_down", "accepted_down", "beneficial", "removed",
          "raw_a", "raw_z", "raw_change", "accepted_a", "accepted_z", "accepted_change",
          "raw_energy", "protected_energy", "down_energy", "down_protected_energy",
          "beneficial_energy", "beneficial_protected_energy", "removed_energy",
          "without_minus_raw_down", "without_minus_raw_beneficial")


def permute_within_windows(mask, seed, task, width=100):
    rng = np.random.default_rng([seed, task, 917])
    chunks = np.asarray(mask, dtype=bool).reshape(-1, width)
    other = rng.permuted(chunks, axis=1)
    np.testing.assert_array_equal(other.sum(1), chunks.sum(1))
    return other.ravel()


class Instrument:
    """Collect aggregate diagnostics on device. Only cut/shuffle modify proposals."""
    def __init__(self, history, weights, n, shuffled=None):
        self.h = history
        self.weights = weights
        self.filter = Filter(history, weights)
        self.mask = torch.zeros(n, device=weights[0].device, dtype=torch.bool)
        self.index = self.mask.new_zeros(1, dtype=torch.long)
        self.totals = self.mask.new_zeros(len(FIELDS), dtype=torch.float64)
        self.prev = [torch.empty_like(w, dtype=torch.float64) for w in weights]
        self.half_grad = [torch.empty_like(b) for b in history.b]
        if history.method == "shuffle":
            if shuffled is None or len(shuffled) != n:
                raise ValueError("paired intervention mask required")
            self.mask.copy_(torch.as_tensor(shuffled, device=self.mask.device))
        self.reset(None)

    def reset(self, _):
        # CUDA graph warm-up does not count as training.
        self.index.zero_()
        self.totals.zero_()
        if self.h.method != "shuffle":
            self.mask.zero_()
        for x, w, f, b, D, start in zip(self.prev, self.weights, self.half_grad,
                                        self.h.b, self.h.D, self.h.ref):
            x.copy_(w)
            f.copy_((x-start) @ D + b)

    def __call__(self, flat):
        a = z = orthogonal = energy = projected = 0.
        components = []
        for w, x, f, D, P in zip(self.weights, self.prev, self.half_grad,
                                  self.h.D, self.h.protected):
            d = w.double() - x
            p = d @ P
            components.append(p)
            r = d - p
            a = a + 2*(d*f).sum()
            z = z + (d*(d @ D)).sum()
            orthogonal = orthogonal + (r*(2*f + r @ D)).sum()
            energy = energy + d.square().sum()
            projected = projected + p.square().sum()
        change = a+z
        down = change < -EPS
        contribution = orthogonal - change
        useful = down & (contribution > EPS)
        if self.h.method == "cut":
            remove = useful
            self.mask.index_copy_(0, self.index, remove.reshape(1))
        elif self.h.method == "shuffle":
            remove = self.mask.index_select(0, self.index).squeeze(0)
        else:
            remove = torch.zeros_like(down)
        if self.h.method != "multi":
            for w, p in zip(self.weights, components):
                w.copy_(w.double() - p*remove)
        self.filter(flat)
        accepted_a = accepted_z = 0.
        for w, x, f, D, start, b in zip(self.weights, self.prev, self.half_grad,
                                         self.h.D, self.h.ref, self.h.b):
            new = w.double()
            step = new-x
            after = (new-start) @ D + b
            accepted_a = accepted_a + 2*(step*f).sum()
            accepted_z = accepted_z + (step*(after-f)).sum()
            x.copy_(new)
            f.copy_(after)
        accepted = accepted_a + accepted_z
        self.totals.add_(torch.stack((
            torch.ones_like(change), down, accepted < -EPS, useful, remove,
            a, z, change, accepted_a, accepted_z, accepted,
            energy, projected, down*energy, down*projected, useful*energy, useful*projected,
            remove*projected, down*contribution, useful*contribution)))
        self.index.add_(1)

    def summarize(self, net):
        stats = dict(zip(FIELDS, self.totals.cpu().tolist(), strict=True))
        if not np.isfinite(list(stats.values())).all():
            raise ArithmeticError("nonfinite intervention diagnostic")
        if int(self.index) != len(self.mask) or stats["steps"] != len(self.mask):
            raise ArithmeticError("incorrect number of measured steps")
        if abs(stats["accepted_change"]-net) > 1e-6:
            raise ArithmeticError("step changes do not telescope")
        if stats["removed"] != int(self.mask.sum()):
            raise ArithmeticError("incorrect number of interventions")
        return dict(**stats, net=net)
