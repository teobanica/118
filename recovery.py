"""Six readings with one unknown gain. Reconstruct the stable polynomial."""
import numpy as np
from itertools import product

reference = np.array([1.445, .805, 1.445, .1, 1.])
def absorption(w):
    a,b,c,alpha,tau=reference
    s=w*w
    P=(a-s)*(c-s)-b*b
    Q=P-alpha*s*(a-s)
    return alpha*tau*b*b*w**3/(Q**2+tau**2*s*P**2)

def recover(w,readings):
    """Return a,b,c,alpha,tau or None if the fitted data are inadmissible."""
    d=np.linalg.solve(np.vander(w**2, 6),w**3/readings)
    if d[0]<=0:
        return None
    d/=d[0]
    # The roots of the even polynomial D(-z^2) lie over roots of D.
    stable=-np.sqrt(-np.roots(d).astype(complex))
    if np.max(stable.real)>=0:
        return None
    h=np.poly(stable).real
    tau=h[4]/h[5]
    alpha=tau*h[1]-1
    if alpha<=0 or tau<=0:
        return None
    a=(h[3]*tau-h[2])/alpha
    c=h[2]-a
    b2=a*c-h[4]
    if min(a,c,b2,h[4])<=0:
        return None
    return np.array([a,np.sqrt(b2),c,alpha,tau])

if __name__=="__main__":
    for w in (np.array([.50,.78,.95,1.26,1.49,1.72]),
              np.array([.65,.70,.75,.80,.85,.90])):
        raw=7*absorption(w)
        p0=recover(w,raw)
        print("frequencies",w,"recovered",p0)
        assert np.max(abs(p0/reference-1))<1.e-6
        for eps in (1.e-6,1.e-5,1.e-4,1.e-3):
            errs=[]
            for signs in product([-1,1],repeat=6):
                result=recover(w,raw*(1+eps*np.array(signs)))
                if result is not None:
                    errs.append(np.max(abs(result/reference-1)))
            print("eps",eps,"admissible",len(errs),"worst relative error",max(errs,default=None))
