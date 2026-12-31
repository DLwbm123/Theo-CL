"""Run from the repository root with python -m results.48.numerics."""
import math

import torch
from torch import nn

from theo_cl.precision import Precision, merge, inverse_pair, PRIOR, MOMENTUM


class Small(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(5,7))
        self.head = nn.ModuleList([nn.Linear(7,3,bias=False) for _ in range(2)])

    def weights(self):
        return [self.w]


def check():
    torch.manual_seed(436)
    net = Small()
    mem = Precision([])
    mem.initialize(net)
    l,r = mem.factors[0]
    raw = torch.zeros_like(net.w).double()
    errors = []
    for i in range(7):
        a,b = torch.randn(5,4,dtype=torch.double),torch.randn(7,3,dtype=torch.double)
        g,h = a@a.T,b@b.T
        x,y,it,err = merge(l,r,g,h)
        (u,v),reg = inverse_pair(x,y)
        # Evaluate the stationary equations by full inversions.
        rhs1 = ((r@torch.linalg.inv(y)).trace()*l+(h@torch.linalg.inv(y)).trace()*g)/len(r)
        rhs2 = ((l@torch.linalg.inv(x)).trace()*r+(g@torch.linalg.inv(x)).trace()*h)/len(l)
        for p,q in ((x,rhs1),(y,rhs2)):
            assert float((p-q).norm()/q.norm())<2.e-8
        s = math.sqrt(PRIOR)
        mem.pre[0] = ((u*s).float(),(v*s).float(),x.float(),y.float())
        l,r = x,y
        center = net.w.detach().clone()
        for k in range(6):
            w = net.w.detach().double().clone()
            net.w.grad = torch.randn_like(net.w)
            net.head[1].weight.grad = torch.zeros_like(net.head[1].weight)
            raw = MOMENTUM*raw+net.w.grad.double()+l@(w-center.double())@r
            direct = PRIOR*(torch.linalg.inv(l)@raw@torch.linalg.inv(r))
            mem.step(net,1,[center],.05)
            projected = mem.pre[0][0] @ (mem.momentum[0] @ mem.pre[0][1])
            errors.append(float((projected.double()-direct).norm()/direct.norm()))
            torch.testing.assert_close(net.w.detach().double(), w-.05*direct,rtol=1.e-5,atol=2.e-6)
    assert max(errors)<2.e-5
    print("KL stationarity and direct raw momentum checks",len(errors),max(errors))


if __name__ == "__main__":
    check()
