"""Finite all-weight corrections preserving outputs, per-case CE or batch CE."""
from time import perf_counter
from types import SimpleNamespace
import json
import math

import numpy as np
import torch
from scipy.linalg import eigh
from torch.nn.functional import one_hot

from blocks import action
from engine import views
from pairs import draw
from panels import groups, value
from pivot import reference
from run import write_csv
from sample import predict
from timepoints import OUT, SEEDS, SITES, guard, setup
from train import inputs, permutations

N = 16
LEVELS = ("F", "P", "L")
SIZES = (.01, .10)
TOL = 1.e-8


def labels(logits, y):
    """CE computed via log1p also for confident predictions."""
    margin = logits - (logits*y).sum(-1,keepdim=True)
    return torch.logaddexp(torch.zeros_like(logits[...,0]),
                           margin.masked_fill(y.bool(), -torch.inf).logsumexp(-1))


def constraints(logits, y, mode):
    if mode == "F":
        return (logits[:,:-1]-logits[:, -1:]).flatten()
    ce = labels(logits, y)
    return ce if mode == "P" else ce.view(2,-1).mean(1)


def jacobians(w, x, y):
    """Derivatives of nine independent logit differences and both CE maps."""
    A,B,C = views(w)
    a = (x@A.T).relu()
    b = (a@B.T).relu()
    z = b@C.T
    eye = torch.eye(10,device=w.device,dtype=w.dtype)
    j3 = (eye[:-1]-eye[-1]).expand(len(x),-1,-1)
    j2 = (j3@C)*(b>0)[:,None,:]
    j1 = (j2@B)*(a>0)[:,None,:]
    full = torch.cat([(J.unsqueeze(-1)*h[:,None,None,:]).flatten(2)
                      for J,h in ((j1,x),(j2,a),(j3,b))],dim=2)
    g = z.softmax(-1)*(1.-y)
    g = g-y*g.sum(1,keepdim=True)
    case = (g[:,None,:-1]@full).squeeze(1)
    return z, (full.flatten(0,1),case,case.view(2,-1,len(w)).mean(1))


class Tangent:
    """Row-normalized, radial-free Jacobian. Use a Gram solve in constraint space."""
    def __init__(self, J, radial, h):
        self.radial = radial
        B = J - (J@radial)[:,None]*radial
        self.scales = B.norm(dim=1).clamp_min(1.e-30)
        self.J = B/self.scales[:,None]
        M = (self.J@self.J.T).cpu().numpy()
        eig, V = eigh(.5*(M+M.T))
        keep = eig > max(1.e-14,1.e-12*eig[-1])
        self.rank = int(keep.sum())
        self.condition = math.sqrt(eig[-1]/eig[keep][0]) if self.rank else 0.
        self.inv = h.new_tensor((V[:,keep]/eig[keep])@V[:,keep].T)
        u = -h.clone()
        for _ in range(2):
            u -= u.dot(radial)*radial
            u -= self.J.T@(self.inv@(self.J@u))
        self.norm = float(u.norm())
        self.p = u/max(self.norm,1.e-30)
        self.orth = float(max((self.J@self.p).abs().max(),radial.dot(self.p).abs()))
        if self.norm>1.e-12 and self.orth>TOL:
            raise ArithmeticError(("tangent",self.rank,self.orth))

    def repair(self,v,length,d,x,y,z,mode):
        # The radial component is exact for the intersection of two spheres.
        center = v - d*d/(2*length)*self.radial
        free2 = d*d - d**4/(4*length**2)
        normal = torch.zeros_like(v)
        target = constraints(z,y,mode)
        error = 0.
        for k in range(9):
            left = free2-normal.dot(normal)
            if left<=0:
                return None,k,error,"radius"
            point = center+normal+left.sqrt()*self.p
            logits = predict(point,x)[0]
            res = constraints(logits,y,mode)-target
            error = float(res.abs().max())
            if not math.isfinite(error):
                raise ArithmeticError("nonfinite residual")
            if error<=TOL/2:
                return point,k,error,"ok"
            if k<8:
                normal -= self.J.T@(self.inv@(res/self.scales))
                normal -= normal.dot(self.radial)*self.radial
                normal -= normal.dot(self.p)*self.p
        return None,k,error,"iterations"


def proxy(memories,w):
    return sum(value(m,w) for m in memories)/len(memories)


def branch(key, mode, ratio, w, v, h, x, y, z, space, records, ref_ok, setup_time):
    tic = perf_counter()
    length = float((v-w).norm())
    d = length*ratio
    candidate = None
    err = 0.
    count = 0
    why = "reference" if not ref_ok else "degenerate"
    slope = space.norm if space else 0.
    if space is not None and slope>1.e-12:
        candidate,count,err,why = space.repair(v,length,d,x,y,z,mode)
    achieved = candidate is not None
    raw = 0.
    if achieved:
        raw = float(proxy(records,v)-proxy(records,candidate))
        step = candidate-v
        hstep = sum(action(m,step) for m in records)/len(records)
        if abs(raw+float((h+.5*hstep).dot(step)))>1.e-10:
            raise ArithmeticError("prediction check")
        if abs(float(step.norm())-d)>TOL or abs(float((candidate-w).norm())-length)>TOL:
            raise ArithmeticError("sphere mismatch")
        if raw<=0:
            why="proxy"
    used = why=="ok"
    end = candidate if used else v
    out = predict(end,x)[0]
    f = out-z
    center_max = float((f-f.mean(1,keepdim=True)).abs().max())
    delta = labels(out,y)-labels(z,y)
    batch = float(delta.view(2,-1).mean(1).abs().max())
    case = float(delta.abs().max())
    if {"F":center_max,"P":case,"L":batch}[mode]>TOL:
        raise ArithmeticError("nonlinear constraint")
    row = dict(**key,mode=mode,ratio=ratio,reference=int(ref_ok),length=length,d=d,
               rank=space.rank if space else 0,condition=space.condition if space else 0.,
               slope=slope,orth=space.orth if space else 0.,predicted=slope*d,
               feasible=int(achieved),used=int(used),status=why,iterations=count,attempt_error=err,
               gain_attempt=raw,gain=raw if used else 0.,move=float((end-v).norm()),
               length_error=abs(float((end-w).norm())-length),
               center_max=center_max,case_max=case,batch_max=batch,
               prob_max=float((labels(out,y).neg().exp()-labels(z,y).neg().exp()).abs().max()),
               q95=float(torch.quantile(delta,.95)),harmed=int((delta>TOL).sum()),
               flips=int((out.argmax(1)!=z.argmax(1)).sum()),setup_seconds=setup_time,
               solve_seconds=perf_counter()-tic)
    return row,end

def selfcheck():
    """Check all analytic maps against reverse-mode derivatives and binary equivalence."""
    a = torch.Generator(device="cuda").manual_seed(2701)
    def noise(*size):
        return torch.randn(*size,device="cuda",dtype=torch.double,generator=a)
    w,x = noise(89400)*.045,noise(6,784)
    y = one_hot(torch.arange(6,device="cuda"),10).double()
    z,js = jacobians(w,x,y)
    for mode,J in zip(LEVELS,js):
        with torch.enable_grad():
            u=w.clone().requires_grad_()
            val=constraints(predict(u,x)[0],y,mode)
            coeff=noise(len(val))
            grad=torch.autograd.grad(val@coeff,u)[0]
        torch.testing.assert_close(grad,coeff@J,rtol=1.e-9,atol=1.e-10)
    b=noise(6,2)
    target=one_hot(torch.arange(6,device="cuda")%2,2).double()
    torch.testing.assert_close(labels(b,target),labels(b+noise(6,1),target))
    torch.testing.assert_close(labels(b,target),-torch.log_softmax(b,1).mul(target).sum(1))
    print("checked",flush=True)


def at_site(key,w,data,mem):
    start=perf_counter()
    v,rec,_,state=reference(w.double(),w,data,mem,key)
    ok=rec["status"]=="accept"
    w,v=w.double(),v.double()
    r=v-w
    length=float(r.norm())
    ref_ok=ok and length>1.e-10
    x,y=torch.cat(data[::2]),torch.cat(data[1::2])
    h=state[3]+sum(action(m,r) for m in mem)/len(mem)
    z,js=jacobians(v,x,y)
    torch.cuda.synchronize()
    shared=perf_counter()-start
    rows,weights=[],[v]
    slopes=[]
    for mode,J in zip(LEVELS,js):
        t0=perf_counter()
        space=Tangent(J,r/length,h) if ref_ok else None
        torch.cuda.synchronize()
        cost=perf_counter()-t0
        slopes.append(space.norm if ref_ok else 0.)
        for ratio in SIZES:
            row,end=branch(key,mode,ratio,w,v,h,x,y,z,space,mem,ref_ok,cost)
            row.update(shared_seconds=shared,reference_status=rec["status"])
            rows.append(row)
            weights.append(end)
    if any(a>b+1.e-9 for a,b in zip(slopes,slopes[1:])):
        raise ArithmeticError(("nested",slopes))
    return rows,torch.stack(weights)


def evaluate(s,sites,mem,X,y):
    """Only locked candidates are evaluated. The first point in each stack is v."""
    target=one_hot(torch.as_tensor(y,device="cuda",dtype=torch.long),10).double()
    for j,perm in enumerate(permutations(s)[:3],1):
        x=torch.as_tensor(inputs(X,perm),device="cuda",dtype=torch.double)
        if j<=2:
            teacher=predict(mem[j-1].anchor,x)[0].softmax(-1)
        for rows,ws in sites:
            t=rows[0]["task"]
            if j>t:
                continue
            logp=predict(ws,x).log_softmax(-1)
            diff=logp[0]-logp[1:]
            ce=(diff*target).sum(-1).mean(-1).tolist()
            acc=logp.argmax(2).eq(target.argmax(1)).double().mean(-1)*100
            change=(acc[1:]-acc[0]).tolist()
            if j<t:
                kl=(diff*teacher).sum(-1).mean(-1).tolist()
            for i,a in enumerate(rows):
                if j==t:
                    a.update(new_ce=ce[i],new_pp=change[i])
                else:
                    for k,val in (("old_ce",ce[i]),("old_pp",change[i]),("old_kl",kl[i])):
                        a[k]=a.get(k,0.)+val/(t-1)
    return [r for records,_ in sites for r in records]


def process(s,X,y):
    data=torch.load(OUT/f"{s}.pt",map_location="cuda",weights_only=True)
    mem=[SimpleNamespace(anchor=w,blocks=[(S,None,R,None) for S,R in layers])
         for w,layers in data["records"]]
    target=one_hot(torch.as_tensor(y[6000:],device="cuda",dtype=torch.long),10).double()
    sites=[]
    for t in (1,2):
        perm=permutations(s)[t]
        current=torch.as_tensor(inputs(X[6000:],perm),device="cuda")
        order,_=groups(s,t,len(target))
        aux=draw(s,t,order,len(target))
        for i,b in enumerate(SITES):
            a=order.reshape(270,1000)[b-1,-N:]
            c=aux[b-1,:N]
            assert len(set(a)|set(c))==2*N
            aa,bb=[torch.as_tensor(v,device="cuda") for v in (a,c)]
            batches=current[aa].double(),target[aa],current[bb].double(),target[bb]
            key=dict(seed=s,task=t+1,block=b)
            sites.append(at_site(key,data["states"][(t-1)*5+i],batches,mem[:t]))
        print("stage",s,t+1,len(sites),guard(),flush=True)
    print("locked",s,flush=True)
    rows=evaluate(s,sites,mem,X[:6000],y[:6000])
    assert len(rows)==60
    return dict(rows=rows,seconds=data["seconds"])


@torch.no_grad()
def main():
    X,y=setup()
    selfcheck()
    all_rows=[]
    times=[]
    for s in SEEDS:
        p=OUT/f"{s}.json"
        if not p.exists():
            t0=perf_counter()
            res=process(s,X,y)
            res["probe_seconds"]=perf_counter()-t0
            tmp=p.with_suffix(".part")
            tmp.write_text(json.dumps(res,allow_nan=False))
            tmp.replace(p)
        res=json.loads(p.read_text())
        all_rows.extend(res["rows"])
        times.append(dict(seed=s,train_seconds=sum(res["seconds"]),probe_seconds=res["probe_seconds"]))
        print("saved",s,round(res["probe_seconds"],2),guard(),flush=True)
    for k,rows in (("branches",all_rows),("cost",times)):
        tmp=OUT/(k+".tmp")
        if tmp.exists():
            raise RuntimeError("partial aggregate")
        write_csv(tmp,rows)
        tmp.replace(OUT/(k+".csv"))
    print("done",torch.cuda.max_memory_allocated(),guard(),flush=True)


if __name__=="__main__":
    main()
