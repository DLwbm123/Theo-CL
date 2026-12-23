"""Use common descent on the sphere through a two-batch reference."""
import math

import torch
from torch.nn.functional import cross_entropy

from .step import correct, LENGTH


def common_direction(grad, u):
    """Maximize the smaller normalized directional improvement in u-perp."""
    scale = grad.norm(dim=1)
    if scale.min() <= 1.e-12:
        return None
    a = grad / scale[:, None]
    a = a - (a @ u)[:, None] * u
    diff = a[1] - a[0]
    t = (-diff.dot(a[0]) / diff.dot(diff).clamp_min(1.e-30)).clamp(0., 1.)
    center = a[0] + t * diff
    size = float(center.norm())
    if size < 1.e-10:
        return None
    p = -center / size
    if abs(float(u.dot(p))) > 1.e-6:
        return None
    if abs(float((-a @ p).min()) - size) > 1.e-7:
        raise ArithmeticError("common gradient projection")
    return p, scale, size


def batch_loss(model, t, samples, weights, *, grad=False):
    with torch.set_grad_enabled(grad):
        x = weights.detach().float().requires_grad_(grad)
        terms = [cross_entropy(model(a, t, vector=x).double(), y) for a, y in samples]
        values = torch.stack(terms).detach()
        if not torch.isfinite(values).all():
            raise ArithmeticError("nonfinite batch loss")
        if not grad:
            return values
        gs = torch.stack([torch.autograd.grad(loss, x)[0].double() for loss in terms])
        if not torch.isfinite(gs).all():
            raise ArithmeticError("nonfinite gradient")
        return values, gs


def cost(history, model, slope, step):
    product = history.gradient(model, step, False)
    return float((slope + .5 * product).dot(step))


def zero():
    return dict(k=0, current=0., history=1., da=0., db=0., error=0.)


@torch.no_grad()
def choices(model, history, t, samples, w, v, ref):
    """Numerical checks use the rounded network parameters, including the final norm."""
    options = {"R": (v, zero()), "C": (v, zero()), "P": (v, zero())}
    stats = dict(feasible=0, eligible=0, rate=0., attempts=0)
    if not ref["reference"]:
        return options, stats
    length = ref["length"]
    targets, grad = batch_loss(model, t, samples, v, grad=True)
    u = (v.double() - w) / length
    direction = common_direction(grad, u)
    if direction is None:
        return options, stats
    p, scale, rate = direction
    stats.update(eligible=1, rate=rate)
    slope = history.gradient(model, w, True)
    denom = -ref["q_reference"]
    if not denom > 0 or abs(cost(history,model,slope,v.double()-w)+denom) > 1.e-9:
        raise ArithmeticError("reference cost")
    best = dict(C=0., P=0.)
    for k in range(1, 9):
        angle = k * math.pi / 16.
        z = (w + length * (math.cos(angle)*u + math.sin(angle)*p)).float()
        step = z.double() - w
        error = abs(float(step.norm()) - length)
        stats["attempts"] += 1
        if not math.isfinite(error):
            raise ArithmeticError("nonfinite radius")
        if error > LENGTH:
            continue
        deltas = targets - batch_loss(model, t, samples, z)
        if deltas.min() < 1.e-7:
            continue
        relative = -cost(history, model, slope, step) / denom
        gain = float((deltas / (length*scale)).min())
        if not math.isfinite(relative) or not math.isfinite(gain):
            raise ArithmeticError("nonfinite merit")
        if relative <= 0:
            continue
        stats["feasible"] += 1
        item = dict(k=k, current=gain, history=relative, da=float(deltas[0]),
                    db=float(deltas[1]), error=error)
        for mode, score in (("C", gain), ("P", relative*gain)):
            if score > best[mode]:
                best[mode] = score
                options[mode] = z, item
    c, p = (options[m][1] for m in ("C","P"))
    if (p["current"] > c["current"] or p["history"] < c["history"]-1.e-12 or
            p["current"]*p["history"] < c["current"]*c["history"]):
        raise ArithmeticError("candidate selection")
    return options, stats


class Selector:
    def __init__(self, mode, capture=None):
        self.mode = mode
        self.capture = capture
        self.seen = set()

    @torch.no_grad()
    def __call__(self, model, history, task, samples, rotate, *, pairwise):
        if rotate or not pairwise:
            raise ValueError("requires the two-batch reference with pairwise products")
        w = model.flat().double()
        # Original fields, including q_final, describe only the reference.
        ref = correct(model, history, task, samples, False, pairwise=True)
        v = model.flat()
        options, stats = choices(model, history, task, samples, w, v, ref)
        if self.capture is not None and task not in self.seen:
            self.capture(model, task, options)
            self.seen.add(task)
        z, selected = options[self.mode]
        if selected["k"]:
            model.assign(z)
        details = {mode.lower()+"_"+k: val for mode in ("C","P")
                   for k, val in options[mode][1].items()}
        return dict(**ref, **stats, **details, chosen=selected["k"],
                    q_written=ref["q_reference"] * selected["history"])
