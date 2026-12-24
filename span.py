"""Independent, longer streams to test the predeclared hard-subspace ceiling."""
import numpy as np
from scipy.linalg import cholesky,qr,solve_triangular

from measures import images,moments,permuted,fit,inner,write
from theo_cl.matrix import extend_basis,projected_fit


def limits(current,w,basis,direction=None):
    f,z = current
    g = z-f@w
    root = cholesky(f)
    white = solve_triangular(root.T,g,lower=True)
    free = qr(basis,mode="full")[0][:,basis.shape[1]:]
    if direction is None:
        direction = free@(free.T@g)
    a = max(0.,inner(g,direction))
    ray = a*a/inner(direction,f@direction) if a>0 else 0.
    orth = qr(root@free,mode="economic")[0] if free.shape[1] else free
    component = orth.T@white
    cap = inner(component,component)
    other = projected_fit(f,z,w,basis)-w
    err = abs(cap-inner(2*g-f@other,other))
    assert err<1.e-8 and ray<=cap+1.e-9
    return (inner(white,white),cap,ray,err),direction


def main():
    x,y,v,vy = images()
    stats = moments(x,y)
    locked = []
    for s in range(52,64):
        rng = np.random.default_rng(s)
        basis = np.empty((100,0))
        h = b = 0.
        for t in range(1,41):
            p = rng.permutation(100)
            f,z = permuted(stats,p)
            if t>=3:
                w = fit(h,b)
                cost,d = limits((f,z),w,basis)
                locked.append((s,t,p,w,basis,cost,d))
            basis = extend_basis(basis,cholesky(f),.95)
            h,b = .5*h+f,.5*b+z
    assert len(locked)==456
    print("locked",len(locked),flush=True)
    valid = moments(v,vy)
    rows = []
    for s,t,p,w,basis,train,d in locked:
        check,_ = limits(permuted(valid,p),w,basis,d)
        out = dict(seed=s,task=t,free=len(w)-basis.shape[1])
        for prefix,vals in (("train",train),("eval",check)):
            for what,val in zip(("all","space","ray","error"),vals,strict=True):
                out[prefix+"_"+what] = val
        rows.append(out)
    write("reach",rows)
    print("done",len(rows),flush=True)


if __name__=="__main__":
    main()
