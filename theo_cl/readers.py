"""Same stored quadratic, alternative readers and fixed-trajectory slope diagnostics."""
from time import perf_counter
from collections import defaultdict
import math

import torch
from torch.nn.functional import cross_entropy

from .budget import product
from .coordinates import factorize, restore
from .step import correct


@torch.no_grad()
def pull(model, history, task, data, rotate, *, pairwise=True):
    """Minimize the historical quadratic on the steepest descent ray, without A/B constraints."""
    assert pairwise and not rotate
    model.eval()
    w = model.flat().double()
    h = history.gradient(model, w, True)
    n = h.norm()
    unit = -h / n.clamp_min(1.e-30)
    curvature = unit.dot(history.gradient(model, unit, False))
    length = min(.03, float(n / curvature.clamp_min(1.e-30)))
    v = (w+length*unit).float().double()
    r = v-w
    change = float((h+.5*history.gradient(model, r, False)).dot(r))
    if not math.isfinite(change):
        raise ArithmeticError("invalid ray model")
    if change >= 0:
        v, change = w, 0.
    def ce(z):
        return torch.stack([cross_entropy(model(x,task,vector=z.float()).double(), y)
                            for x,y in data])
    da, db = (ce(v)-ce(w)).tolist()
    model.assign(v)
    return dict(reference=int(change<0), rotated=0, code="ray", q_reference=change,
                q_final=change, length=float((v-w).norm()), first=da, second=db)


class Shift:
    """For identical anchors and curvature the slope error is independent of position."""
    def __init__(self, memory, offset):
        self.memory, self.offset = memory, offset

    def gradient(self, model, vector, anchored):
        g = self.memory.gradient(model, vector, anchored)
        return g+self.offset if anchored else g


class Probes:
    def __init__(self):
        self.seconds = self.host_bytes = 0
        self.epoch = defaultdict(int)
        self.events = []
        self.offset = {}

    @torch.no_grad()
    def advance(self, model, previous, memory):
        """Transport each error on C's path, with no shadow state used in training."""
        m = memory.count
        if m == 1:
            return
        torch.cuda.synchronize()
        before = perf_counter()
        prev = self.offset.get("P")
        prior = model.layers(prev) if prev is not None else [None]*len(previous)
        values = {key: [] for key in "DUP"}
        pieces = []
        for w, old, new, error in zip(model.weights(), previous, memory.blocks, prior, strict=True):
            point = w.flatten(1)
            arriving = product(old[:2],point)-old[2]
            exact = product(new[:2],point)-new[2]
            sides = new[:2]
            def project(g):
                return restore(sides,factorize(sides,g))
            recursive = arriving.double()
            if error is not None:
                recursive = recursive+(m-1)*error.flatten(1)
            targets = (torch.zeros_like(exact), project(arriving), project(recursive))
            pieces.append(exact.flatten().double()/m)
            for key, target in zip("DUP",targets,strict=True):
                values[key].append((target.double()-exact.double()).flatten()/m)
        self.offset = {key:torch.cat(x) for key,x in values.items()}
        self.size = float(torch.cat(pieces).norm())
        if not self.size>0 or not math.isfinite(self.size):
            raise ArithmeticError("invalid incoming slope")
        torch.cuda.synchronize()
        self.seconds += perf_counter()-before

    @torch.no_grad()
    def __call__(self, model, history, task, data, rotate, *, pairwise):
        from sets import cpu_copy
        assert not rotate and pairwise
        self.epoch[task] += 1
        e = self.epoch[task]
        if task < 2 or e not in (1,10):
            return correct(model, history, task, data, False, pairwise=True)
        torch.cuda.synchronize()
        tick = perf_counter()
        w = model.flat().double()
        snapshot = cpu_copy(model)
        torch.cuda.synchronize()
        self.seconds += perf_counter()-tick
        ref = correct(model, history, task, data, False, pairwise=True)
        torch.cuda.synchronize()
        tick = perf_counter()
        chosen = model.flat()
        states = {"0":w.float().cpu(), "C":chosen.cpu()}
        anchor_step = chosen.double()-w
        h = history.gradient(model,w,True)
        def evaluate(slope, step, quadratic):
            return float((slope+.5*quadratic).dot(step))
        ref_quad = history.gradient(model,anchor_step,False)
        ref_value = evaluate(h,anchor_step,ref_quad)
        rows = []
        for label in "DUP":
            model.assign(w)
            shift = self.offset[label]
            shadow = Shift(history,shift)
            act = correct(model,shadow,task,data,False,pairwise=True)
            end = model.flat()
            states[label] = end.cpu()
            step = end.double()-w
            delta = step-anchor_step
            q = history.gradient(model,step,False)
            hs = shadow.gradient(model,w,True)
            value = evaluate(h,step,q)
            other = evaluate(hs,step,q)
            other_ref = evaluate(hs,anchor_step,ref_quad)
            gap = value-ref_value
            gap_alt = other-other_ref
            signed = float((-shift).dot(delta))
            residual = abs(gap-gap_alt-signed)
            if max(residual,abs(ref_value-ref["q_final"]),abs(other-act["q_final"]))>1.e-10:
                raise ArithmeticError("inconsistent direct response")
            rows.append(dict(task=task+1, epoch=e, variant=label,
                full_step=ref["reference"], alt_step=act["reference"],
                full_length=float(anchor_step.norm()), alt_length=float(step.norm()),
                step_error=float(delta.norm()), relative_step=float(delta.norm()/anchor_step.norm().clamp_min(1.e-12)),
                slope=float(self.size), relative_slope=float(shift.norm())/self.size,
                full_at_full=ref_value, full_at_alt=value, alt_at_full=other_ref, alt_at_alt=other,
                gap=gap, gap_alt=gap_alt, response=signed, residual=residual,
                reversed=int(abs(gap)>1.e-12 and abs(gap_alt)>1.e-12 and gap*gap_alt<0),
                tied=int(min(abs(gap),abs(gap_alt))<=1.e-12)))
        model.assign(chosen)
        assert torch.equal(model.flat(),chosen)
        self.host_bytes += sum(v.numel()*v.element_size() for v in (*snapshot.values(),*states.values()))
        self.events.append((task,snapshot,states,rows))
        torch.cuda.synchronize()
        self.seconds += perf_counter()-tick
        return ref

    @torch.no_grad()
    def measure(self,model,held):
        """First access to held-out data occurs after all validation selections."""
        from sets import score
        from statistics import mean
        assert len(self.events)==16
        start = perf_counter()
        model.eval()
        measurements = []
        for task,snapshot,states,rows in self.events:
            model.load_state_dict(snapshot)
            by = {}
            for code,state in states.items():
                model.assign(state.to("cuda"))
                scores = [score(model,i,held[i]) for i in range(task+1)]
                by[code] = (mean(a for a,b in scores[:-1]),mean(b for a,b in scores[:-1]),*scores[-1])
            for row in rows:
                for i,field in enumerate(("old_ce","old_pct","new_ce","new_pct")):
                    for name,key in (("base","0"),("full","C"),("alt",row["variant"])):
                        row[name+"_"+field] = by[key][i]
                measurements.append(row)
        self.events.clear()
        self.measure_seconds = perf_counter()-start
        return measurements
