"""Find the steepest feasible direction of a sum of one-sided slopes."""
import numpy as np
from scipy.optimize import lsq_linear


def closest(gram):
    """Gram order: projected h, projected slopes divided by m, -q.

    Minimize ||v + A' alpha - nu q|| with 0<=alpha<=1 and nu>=0.
    Normalize columns before the bounded least-squares solve.
    """
    g = np.asarray(gram,dtype=float)
    if g.ndim!=2 or len(g)<3 or g.shape[0]!=g.shape[1] or not np.isfinite(g).all():
        raise ValueError("invalid gradient Gram matrix")
    g = (g+g.T)*.5
    norms = np.sqrt(np.maximum(g.diagonal(),1e-30))
    G = g / norms[None,:] / norms[:,None]
    vals,V = np.linalg.eigh(G)
    if vals[0]<-1.e-7:
        raise ArithmeticError("invalid inner products")
    factor = np.sqrt(vals.clip(min=0.))[:,None]*V.T
    top = norms[1:]/norms[0]
    top[-1] = np.inf
    res = lsq_linear(factor[:,1:],-factor[:,0],bounds=(0.,top),method="bvls",
                     tol=1e-13,max_iter=200)
    w = np.r_[1.,res.x*norms[0]/norms[1:]]
    w[1:-1] = w[1:-1].clip(0.,1.)
    w[-1] = max(0.,w[-1])
    distance = np.linalg.norm(factor@(w*norms))
    if not np.isfinite(distance):
        raise ArithmeticError("nonfinite distance")
    return w,float(distance)


def verify_direction(dots, distance, norm):
    """Check the physical directional derivative and both tangent conditions.

    dots contain h'p, a_i'p / m, u'p, q'p in that order.
    """
    slope = dots[0]+np.maximum(dots[1:-2],0.).sum()
    error = max(abs(slope+distance)/max(norm,1e-14),abs(dots[-2]),-dots[-1])
    if not np.isfinite(error) or error>1.e-6:
        raise ArithmeticError(f"uncertified full direction {error:.3e}")
    return float(error)
