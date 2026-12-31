"""Task-incremental convolutional adaptation of Kao et al., NeurIPS 2021.

Algorithm 1 with the shared project's validation schedule, task heads,
BatchNorm rule and layerwise predictive Fisher. See results/48/plan.md.
"""
import math
from time import perf_counter

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .vision import patch_rows, sensitivities

PRIOR = .001  # p_w squared, Supplement Table 1, task-incremental Split CIFAR
MOMENTUM = .9
ALPHA = 1.e-10


def symmetric(a):
    return (a+a.T)*.5


def eig_ratio(prior, new):
    """Eigenvalues of the new factor relative to a positive definite prior."""
    L = torch.linalg.cholesky(prior)
    tmp = torch.linalg.solve_triangular(L,new,upper=False)
    B = torch.linalg.solve_triangular(L,tmp.T,upper=False)
    lam = torch.linalg.eigvalsh(symmetric(B)).cpu().numpy()
    if not np.isfinite(lam).all() or lam[0]<-1.e-5*max(1.,lam[-1]):
        raise ArithmeticError("indefinite relative Fisher")
    return lam.clip(min=0.)


def merge(X,Y,C,D):
    """Find a KL stationary product approximating X (x) Y + C (x) D.

    Equations 58-59 reduce to four scalar weights. In whitened coordinates
    tr(X inv(aX+bC)) = sum_i 1/(a+b*lambda_i), likewise for C.
    """
    x,y = eig_ratio(X,C),eig_ratio(Y,D)
    if x.max()==0. or y.max()==0.:
        return X,Y,0,0.
    pi = math.sqrt(float((X.trace()*D.trace())/(C.trace()*Y.trace())))
    weights = np.array([1.,pi,1.,1./pi])
    for k in range(512):
        a,b,c,d = weights
        r,s = 1./(a+b*x),1./(c+d*y)
        target = np.array([s.mean(),(y*s).mean(),r.mean(),(x*r).mean()])
        residual = float(np.max(np.abs(target/weights-1.)))
        if residual < 1.e-9:
            return symmetric(a*X+b*C),symmetric(c*Y+d*D),k,residual
        weights += .3*(target-weights)
    raise ArithmeticError("KL product did not converge")


def inverse_pair(x,y):
    inv = [symmetric(torch.cholesky_inverse(torch.linalg.cholesky(a))) for a in (x,y)]
    # Bound the relative contribution of alpha^2 I before omitting it in FP32.
    bound = ALPHA**2*float(inv[0].abs().sum(1).max()*inv[1].abs().sum(1).max())
    if not 0. <= bound < 1.e-9:
        raise ArithmeticError("regularizer exceeds numerical tolerance")
    return tuple(inv),bound


def storage(arrays):
    return sum(x.untyped_storage().nbytes() for x in arrays)


class Precision:
    def __init__(self,records):
        self.records = records
        self.factors = []
        self.pre = []
        self.momentum = []
        self.momentum_at_best = None

    @torch.no_grad()
    def initialize(self,net):
        for w in net.weights():
            shape = w.flatten(1).shape
            self.factors.append(tuple(torch.eye(n,dtype=torch.float64,device=w.device)
                                      *math.sqrt(PRIOR) for n in shape))
            self.momentum.append(torch.zeros_like(w.flatten(1)))
        self.pre = [None]*len(self.factors)

    @torch.no_grad()
    def update(self,net,x,t):
        assert len(self.records)==t
        net.eval()
        taps = []
        with torch.enable_grad():
            outputs = net(x,t,capture=taps)
            sensitiv = sensitivities(outputs,taps)
        max_iter, max_err, max_reg = 0,0.,0.
        for j,((features,_),curv) in enumerate(zip(taps,sensitiv,strict=True)):
            a = patch_rows(features,j).double()
            fresh = (symmetric(curv.double()),symmetric((a.T@a)/len(a)))
            L,R = self.factors[j]
            B,A,it,err = merge(L,R,*fresh)
            (left,right),reg = inverse_pair(B,A)
            # Store the raw momentum. Changing a poorly conditioned metric
            # can amplify roundoff if the projected momentum is carried instead.
            self.momentum[j] = self.momentum_at_best[j].to(device=L.device)
            self.factors[j] = (B,A)
            self.pre[j] = ((left*math.sqrt(PRIOR)).float(),(right*math.sqrt(PRIOR)).float(),
                           B.float(),A.float())
            max_iter,max_err,max_reg = max(max_iter,it),max(max_err,err),max(max_reg,reg)
        self.momentum_at_best = None
        pbytes = storage([x for pair in self.factors for x in pair])
        mbytes = storage(self.momentum)
        self.records.append(dict(after=t+1, history_bytes=pbytes+mbytes,
                                 precision_bytes=pbytes, momentum_bytes=mbytes,
                                 factor_cache_bytes=storage([x for pair in self.pre for x in pair]),
                                 center_work_bytes=mbytes, kl_iterations=max_iter,
                                 kl_residual=max_err, regularizer_bound=max_reg))

    @torch.no_grad()
    def step(self,net,t,centers,lr):
        for w,m,p,origin in zip(net.weights(),self.momentum,self.pre,centers,strict=True):
            W,grad = w.flatten(1),w.grad.flatten(1)
            m.mul_(MOMENTUM).add_(grad)
            if p is None:
                m.add_(W-origin,alpha=PRIOR)
                W.add_(m,alpha=-lr)
            else:
                left,right,g,a = p
                m.addmm_(g,(W-origin)@a)
                W.addmm_(left,m@right,alpha=-lr)
        if t==0:
            for w in net.norm.parameters():
                w.add_(w.grad,alpha=-lr)
        head = net.head[t].weight
        head.add_(head.grad,alpha=-lr)

    def fit(self,net,split,seed,t):
        from sets import cpu_copy, score
        torch.cuda.synchronize()
        start = perf_counter()
        if t==0:
            self.initialize(net)
        centers = [w.detach().flatten(1).clone() if t else torch.zeros_like(w.flatten(1))
                   for w in net.weights()]
        (x,y),valid = split
        best,wait,lr = math.inf,0,.05
        for e in range(1,201):
            torch.manual_seed(810000+seed*10000+t*300+e)
            order = torch.as_tensor(np.random.default_rng([seed,t,e,501]).permutation(len(x)),device=x.device)
            net.train()
            for idx in order.split(64):
                net.zero_grad(set_to_none=True)
                cross_entropy(net(x[idx],t),y[idx]).backward()
                self.step(net,t,centers,lr)
            val,acc = score(net,t,valid)
            if val<best:
                best,best_epoch,best_acc,wait,state = val,e,acc,0,cpu_copy(net)
                self.momentum_at_best = [u.cpu().clone() for u in self.momentum]
            else:
                wait += 1
            if e==1 or e%25==0:
                print("epoch",seed,8,t+1,e,best_epoch,round(best,5),0,0,0,flush=True)
            if wait==6:
                lr *= .5
                wait = 0
                if lr<.05/1000:
                    break
        net.load_state_dict(state)
        torch.cuda.synchronize()
        stage = dict(after=t+1,epochs=e,selection=best_epoch,initial_lr=.05,
                     validation_loss=best,validation_pct=best_acc,fit_seconds=perf_counter()-start,
                     correction_seconds=0.,corrections=0,accepted=0,rotated=0,kept_rotations=0)
        return state,stage,[]
