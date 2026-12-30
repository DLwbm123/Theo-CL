"""Two-batch constrained correction and optional endpoint rotation in the CNN."""
import math

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from levels import Model
from pairs import solve
from pivot import circle, geometry, row_products

EPS = 1e-6
LENGTH = 1e-7


def unit(v):
    n = v.norm()
    if not torch.isfinite(n):
        raise ArithmeticError("nonfinite basis")
    return v/n if n > 1e-12 else None


@torch.no_grad()
def correct(model, history, task, data, rotate, *, pairwise=True, normal=None, frontier=None,
            choice=None):
    """A is a subset of the completed epoch, B a different current training subset."""
    model.eval()
    w = model.flat().double()
    row = dict(reference=0, rotated=0, code="basis", q_reference=0., q_final=0.,
               length=0., difference=0., first=0., second=0., match_a=0., match_b=0.,
               angle=0., tries=0, kkt=0., stationary=0.)
    if choice is not None:
        if rotate or normal is not None or frontier is not None:
            raise ValueError("incompatible correction options")
        row.update(choice.blank())

    def losses(v, count=2, grad=False):
        with torch.set_grad_enabled(grad):
            x = v.float().detach().requires_grad_(grad)
            ce = torch.stack([cross_entropy(model(a,task,vector=x).double(), y)
                              for a,y in data[:count]])
            if not torch.isfinite(ce).all():
                raise ArithmeticError("nonfinite probe")
            if not grad:
                return ce
            G = torch.stack([torch.autograd.grad(c,x,retain_graph=i+1<count)[0].double()
                             for i,c in enumerate(ce)])
            return ce.detach(), G

    def repair(normals, direction, x, J, target, length):
        # The fixed-normal Newton iteration always evaluates the float32 candidate.
        if torch.linalg.cond(J) > 1e10:
            return None
        inv = torch.linalg.inv(J)
        for i in range(9):
            rem = 1.-x.dot(x)
            if not torch.isfinite(rem) or rem <= 0:
                return None
            trial = (w+length*(x @ normals+rem.sqrt()*direction)).float().double()
            err = losses(trial,len(x))-target[:len(x)]
            if err.abs().max() < 1e-7 or i == 8:
                return trial
            x = x-(inv @ err)/length

    def H(v):
        return history.gradient(model, v, False)

    base, G = losses(w, grad=True)
    if normal is not None:
        if rotate or normal.shape!=w.shape or abs(float(normal.norm())-1.)>1.e-8:
            raise ValueError("invalid extra normal")
        tangents = G - (G @ normal)[:,None]*normal
    else:
        tangents = G
    u = unit(-tangents[0])
    if u is None:
        return row
    q = unit(-tangents[1]+u.dot(tangents[1])*u)
    if q is None:
        return row
    h = history.gradient(model,w,True)
    U, V = [], []
    fixed = [u] if normal is None else [normal,u]
    for i in range(3):
        p = (-h if i == 0 else V[-1]) if i < 2 else q
        for _ in range(2):
            for v in fixed+U:
                p = p-v.dot(p)*v
        p = unit(p)
        if p is None:
            return row
        U.append(p)
        V.append(H(p))
    augment = getattr(choice, "augment", None)
    if augment is not None:
        p = augment(model, history, h, u, q, U, row)
        if p is not None:
            U.append(p)
            V.append(H(p))
    U, V = torch.stack(U), torch.stack(V)
    b, K = U @ h, V @ U.T
    small = Model(b.cpu().numpy(), K.cpu().numpy())
    side_constraint = -(U @ q).cpu().numpy()
    if choice is None:
        coeff, info = solve(small, side_constraint, "joint2")
    else:
        coeff, info = choice.solve(model, history, small, U, side_constraint, row)
        if info["reason"] != "step":
            row.update(code=info["reason"], kkt=info["residual"])
            return row
    row["kkt"] = info["residual"]
    d = w.new_tensor(coeff) @ U
    ell = info["length"]
    N = u[None]
    v = repair(N, d/ell, w.new_zeros(1), G[:1] @ N.T, base, ell)
    if v is not None and losses(v)[1] > base[1]+EPS:
        N = torch.stack((u,q))
        init = (N @ d)/ell
        side = unit(d-(N @ d) @ N)
        v = None if side is None else repair(
            N, side, init, row_products(G, N, pairwise=pairwise), base, ell)
    row["code"] = "domain"
    if v is None:
        return row
    r = v-w
    actual = float(r.norm())
    match = losses(v)
    da, db = (match-base).tolist()
    row["code"] = "reference_check"
    if abs(actual-ell)>LENGTH or abs(da)>EPS or db>EPS:
        return row
    Hr = H(r)
    change = float((h+.5*Hr).dot(r))
    if not math.isfinite(change):
        raise ArithmeticError("bad reference")
    if change>=0:
        row["code"] = "reference_cost"
        return row
    if choice is not None and not choice.accept(model,history,r,change,row):
        row["code"] = "envelope"
        return row
    row.update(reference=1, q_reference=change, q_final=change, length=actual, first=da,
               second=db, code="reference")
    if frontier is not None:
        if rotate or normal is not None or not pairwise:
            raise ValueError("expected the unmodified two-batch reference")
        del V
        N = torch.stack((u,q))
        J = row_products(G, N, pairwise=True)

        def realize(coords, drop):
            # Use the original Newton repair, now targeting a nonzero decrease on B.
            z = w.new_tensor(coords) @ U
            radius = float(z.norm())
            side = unit(z-(N @ z) @ N)
            if side is None or radius<=1.e-12:
                return None
            target = base-base.new_tensor([0.,drop])
            trial = repair(N,side,(N @ z)/radius,J,target,radius)
            if trial is None:
                return None
            r = trial-w
            length = float(r.norm())
            first,second = (losses(trial)-base).tolist()
            cost = float((h+.5*H(r)).dot(r))
            if not all(map(math.isfinite,(cost,length,first,second))):
                raise ArithmeticError("invalid repaired candidate")
            return trial, (length,first,second,cost)

        v = frontier(small,coeff,(U @ q).cpu().numpy(),-float(G[1].dot(q)),realize,v,row)
    model.assign(v)
    if not rotate:
        return row

    _, Gv = losses(v, grad=True)
    geo = geometry(Gv, r, h+Hr, h, "turn", pairwise=pairwise)
    if geo is None:
        row["code"] = "tangent"
        return row
    N, e, p, info = geo
    E = torch.stack([e,p])
    mat = row_products(torch.stack([H(e), H(p)]), E, pairwise=pairwise).cpu().numpy()
    lin = (E @ (h+Hr)).cpu().numpy()
    angle, gain, residual = circle(info["free_size"],lin,.5*(mat+mat.T))
    row.update(angle=angle,stationary=residual,code="stationary")
    if gain <= 0:
        return row
    x0 = N @ r/actual
    for i in range(3):
        t = angle/(2**i)
        row.update(tries=i+1,code="repair")
        z = repair(N, math.cos(t)*e+math.sin(t)*p, x0,
                   row_products(Gv, N, pairwise=pairwise), match, actual)
        if z is None:
            continue
        step = z-w
        err = float(abs(step.norm()-actual))
        values = losses(z)
        da, db = (values-base).tolist()
        a, b = (values-match).tolist()
        row["code"] = "match"
        if err>LENGTH or max(abs(da),db,abs(a),abs(b))>EPS:
            continue
        cost = float((h+.5*H(step)).dot(step))
        if not math.isfinite(cost):
            raise ArithmeticError("nonfinite rotation")
        row["code"] = "cost"
        if cost < change:
            model.assign(z)
            row.update(rotated=1, code="turn", q_final=cost, first=da, second=db,
                       difference=err, match_a=a, match_b=b)
            break
    return row
