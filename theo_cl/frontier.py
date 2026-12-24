"""A normalized two-objective problem on the existing three-dimensional subspace."""
import math

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from ranges import trust
from .step import correct, EPS, LENGTH

FIELDS = ("solved","base_len","base_a","base_b","base_q","base_probe","base_gain",
          "start_fraction","fraction","upper","ideal_drop","drop","inner_error",
          "used","probe_change")
TRIAL = ("pred","radius","measured","length","first","second","cost","valid","probe")
EXTRA = FIELDS+tuple(k+"_"+f for k in ("j","i") for f in TRIAL)


def balance(model, x0, axis):
    """Maximize min(predicted old decrease / optimum, normalized new decrease)."""
    norm = np.linalg.norm
    R = min(float(norm(x0)),.03)
    gain = model.decrease(x0)
    if not (0<R and gain>0 and abs(norm(axis)-1.)<=1.e-8 and model.eig[0]>=0):
        raise ArithmeticError("invalid reference geometry")
    s = axis/norm(axis)
    p = float(s @ x0)/R
    if not -1.e-8<=p<=1.+1.e-8:
        raise ArithmeticError("reference violates halfspace")
    p = float(np.clip(p,0.,1.))
    low,high = p,1.
    best = x0
    residual = 0.
    N = np.linalg.qr(s[:,None],mode="complete")[0][:,1:]
    K = N.T @ model.K @ N
    b = N.T @ model.b
    cross = N.T @ model.K @ s
    for _ in range(32):
        t = .5*(low+high)
        if t>=1. or t<=low:
            break
        # A fixed progress level cuts the ball in a two-dimensional disk.
        y,info = trust(b+(R*t)*cross,K,R*math.sqrt((1.-t)*(1.+t)))
        x = (R*t)*s + N @ y
        residual = max(residual,info["residual"])
        if model.decrease(x) >= t*gain:
            low,best = t,x
        else:
            high = t
    # Closest displacement to the original solution on this same disk.
    side = x0 - (s @ x0)*s
    length = norm(side)
    limit = R*math.sqrt((1.-low)*(1.+low))
    baseline = (R*low)*s+side*min(1.,limit/max(length,1.e-15))
    a,c = model.decrease(best)/gain,model.decrease(baseline)/gain
    if not (np.isfinite([a,c,low,high,residual]).all() and
            high-low<=3.e-10 and residual<=1.e-8 and a>=max(low,c)-1.e-7 and a<=1.+1.e-7 and
            all(norm(x)<=R+1.e-9 and abs(s @ x-R*low)<=1.e-9 for x in (best,baseline))):
        raise ArithmeticError("uncertified restricted frontier")
    return best,baseline,dict(base_gain=gain,start_fraction=p,fraction=low,upper=high,
                              inner_error=residual,j_pred=a,i_pred=c)


def acceptable(reference_b, drop, radius, length, first, second, cost):
    return (0<length<=.03+LENGTH and abs(length-radius)<=LENGTH and
            abs(first)<=EPS and abs(second+drop)<=EPS and
            second<min(0.,reference_b)-1.e-7 and cost<0.)


class Progress:
    """Use one fixed write rule. The early-batch measurement never enters that rule."""
    measure_early = True

    def __init__(self,mode):
        if mode not in ("J","I","C"):
            raise ValueError("invalid progress rule")
        self.mode = mode

    @torch.no_grad()
    def __call__(self,model,history,task,data,rotate,*,pairwise):
        if rotate or not pairwise or len(data)!=3 or any(len(x)!=128 for x,_ in data):
            raise ValueError("three batches of 128 required")
        model.eval()
        x,y = data[2]
        def probe(v):
            loss = float(cross_entropy(model(x,task,vector=v.float()).double(),y))
            if not math.isfinite(loss):
                raise ArithmeticError("invalid diagnostic")
            return loss

        base = model.flat()
        before = probe(base)
        audit = dict.fromkeys(EXTRA,0.)
        def choose(small,x0,axis,rate,realize,reference,row):
            joint,closest,stats = balance(small,x0,axis)
            ideal = min(float(np.linalg.norm(x0)),.03)*rate*np.linalg.norm(axis)
            drop = float(ideal*stats["fraction"])
            if not (math.isfinite(ideal) and ideal>0 and 0<=drop<=ideal):
                raise ArithmeticError("invalid progress scale")
            audit.update(stats,solved=1,base_len=row["length"],base_a=row["first"],
                         base_b=row["second"],base_q=row["q_final"],ideal_drop=float(ideal),
                         drop=drop,base_probe=probe(reference)-before)
            chosen = reference
            values = None
            for k,coords in (("j",joint),("i",closest)):
                radius = float(np.linalg.norm(coords))
                audit[k+"_radius"] = radius
                candidate = realize(coords,drop)
                if candidate is None:
                    continue
                v,(length,da,db,cost) = candidate
                ok = acceptable(row["second"],drop,radius,length,da,db,cost)
                audit.update({k+"_"+f:value for f,value in zip(TRIAL[2:],
                             (1,length,da,db,cost,int(ok),probe(v)-before),strict=True)})
                if self.mode==k.upper() and ok:
                    chosen = v
                    values = length,da,db,cost
            if values is not None:
                length,da,db,cost = values
                row.update(q_reference=cost,q_final=cost,first=da,second=db,length=length,
                           code="progress")
                audit["used"] = 1
            return chosen

        row = correct(model,history,task,data[:2],False,pairwise=True,frontier=choose)
        if row["reference"]:
            audit["probe_change"] = probe(model.flat())-before
            key = self.mode.lower()+"_probe" if audit["used"] else "base_probe"
            if abs(audit["probe_change"]-audit[key])>1.e-8:
                raise ArithmeticError("unexpected write")
        elif not torch.equal(base,model.flat()):
            raise ArithmeticError("failed reference changed weights")
        if not all(math.isfinite(float(v)) for v in audit.values()):
            raise ArithmeticError("invalid measurements")
        row.update(audit)
        return row
