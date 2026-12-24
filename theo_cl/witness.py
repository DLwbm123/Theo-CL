"""An epoch-wide directional requirement for an end-of-epoch correction."""
import torch

from .step import correct, unit

TOL = 1.e-7
EXTRA = ("raw_ref","raw_length","raw_q","raw_a","raw_b","raw_path",
         "path_effect","conflict","retried","witness_norm","samples")


class Epoch:
    """Accumulate one gradient over the current epoch only, before filtering."""
    def __init__(self, mode):
        if mode not in ("W","V","C"):
            raise ValueError("unknown policy")
        self.mode = mode
        self.total = None
        self.samples = 0

    @torch.no_grad()
    def observe(self, model, count):
        weights = model.weights()
        if self.total is None:
            self.total = [torch.zeros_like(w) for w in weights]
        for dest, w in zip(self.total,weights,strict=True):
            dest.add_(w.grad, alpha=count)
        self.samples += count

    @torch.no_grad()
    def __call__(self, model, history, task, data, rotate, *, pairwise):
        if rotate or not pairwise or self.total is None or not self.samples:
            raise RuntimeError("invalid epoch context")
        n = self.samples
        gradient = torch.cat([g.flatten() for g in self.total]).double()/n
        self.total,self.samples = None,0
        normal = unit(gradient)
        if normal is None:
            raise ArithmeticError("degenerate epoch gradient")
        norm = float(gradient.norm())
        del gradient
        base = model.flat()
        raw = correct(model,history,task,data,False,pairwise=True)
        def effect():
            return float((model.flat().double()-base.double()).dot(normal))
        before = effect()
        conflict = bool(raw["reference"] and before>TOL)
        retry = conflict and self.mode=="W"
        row = dict(raw)
        after = before
        if conflict and self.mode!="C":
            model.assign(base)
            after = 0.
            if retry:
                row = correct(model,history,task,data,False,pairwise=True,normal=normal)
                after = effect()
            if not retry or abs(after)>TOL:
                model.assign(base)
                after = 0.
                row.update(reference=0,code="path_check" if retry else "veto",
                           first=0.,second=0.,length=0.,q_reference=0.,q_final=0.)
        if self.mode!="C" and after>TOL:
            raise ArithmeticError("violated path constraint")
        if not row["reference"] and not torch.equal(base,model.flat()):
            raise ArithmeticError("unexpected write")
        row.update(raw_ref=raw["reference"],raw_length=raw["length"],
                   raw_q=raw["q_final"],raw_a=raw["first"],raw_b=raw["second"],
                   raw_path=before,path_effect=after,conflict=int(conflict),
                   retried=int(retry),witness_norm=norm,samples=n)
        return row
