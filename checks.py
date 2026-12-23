"""Independent formula checks. Run with Python 3 and NumPy, SciPy, SymPy."""
import numpy as np
import sympy as sp
from scipy.constants import atomic_mass, hbar, k as kB
from scipy.optimize import brentq

s, L = sp.symbols("s L", positive=True)  # s = omega^2 and L = tau^2
R = sp.Rational


def polynomials(a, b2, c, alpha):
    """For gamma=1, check both derivatives of the absorption expansion."""
    P = (a-s)*(c-s)-b2
    Q = P-alpha*s*(a-s)
    D = Q**2+L*s*P**2
    H = sp.expand(3*D-2*s*D.diff(s))
    Z = sp.expand(s*(Q*P).diff(s)-2*Q*P)
    A0 = alpha*sp.sqrt(L)*b2*s**R(3, 2)/D
    A2 = A0*R(3, 2)*b2*s*P*Q/D**2
    # Multiply the s derivative by 2sD/A0. At an H root only the Z term
    # survives in the derivative of the first nonlinear correction.
    assert sp.factor(2*s*D*A0.diff(s)/A0-H) == 0
    assert sp.factor(2*s*D*A2.diff(s)/A0
                     -3*b2*s*(Z+R(3, 2)*Q*P*H/D)/D) == 0
    return P, Q, D, H, Z, A0, A2


def roots(f):
    """Positive real roots, separated by exact rational interval arithmetic."""
    return [(lo+hi)/2 for (lo, hi), mult in sp.intervals(f, eps=R(1,10**24))
            if lo > 0 for _ in range(mult)]


def example():
    a, b2, alpha = R(289,200), R(161,200)**2, R(1,10)
    P, Q, D, H, Z, A0, A2 = [
        f.subs(L, 1) for f in polynomials(a, b2, a, alpha)]
    hroots, zroots = roots(H), roots(Z)
    print("H positive roots", [float(x) for x in hroots])
    print("Z positive roots", [float(x) for x in zroots])
    u = s*Q.diff(s)/Q
    T = sp.sqrt((4*u-3)/(4*u-7))*abs(Q/(sp.sqrt(s)*P))
    print("tau thresholds at outer Z roots",
          [float(T.subs(s,x))
           for x in (zroots[0],zroots[-1])])
    shift = -3*b2*sp.sqrt(s)*Z/(2*D*H.diff(s))
    print("s, omega, height, d omega/d(F^2), d height/d(F^2)")
    rates = []
    for r in hroots:
        if H.diff(s).subs(s,r)<0:
            rates.append(float(shift.subs(s,r)))
            print(*(f"{float(f.subs(s,r)):.12f}"
                    for f in (s, sp.sqrt(s), A0, shift, A2)))


    print("Ratio of slopes", rates[0]/rates[1])


def fold():
    b2, L0 = R(16,9), R(7,15)
    P, Q, D, H, Z, *_ = polynomials(1, b2, R(73,9), R(80,9))
    H0 = H.subs(L,L0)
    print("H at fold:", sp.factor(H0))
    assert H0.subs(s,1)==H0.diff(s).subs(s,1)==0
    assert sp.Poly(H0,s).count_roots(0,sp.oo)==2  # distinct roots
    print("H at fold, positive roots with multiplicity",
          [float(r) for r in roots(H0)])
    for x in (R(55,100), R(551,1000)):
        print("s =", x, "H =", H0.subs(s,x), "Z =", Z.subs(s,x))
    assert sp.Poly(Z,s).count_roots(R(55,100),R(551,1000))==0
    Hss, HL, Jt = (sp.factor(f.subs({s:1,L:L0})) for f in
                   (H.diff(s,2),H.diff(L),3*b2*s*Z/D))
    print("Hss, H_L, J_t:", Hss, HL, Jt)
    for name,val in [("d tcrit/dL", -HL/Jt), ("d Lcrit/dt", -Jt/HL),
                     ("s split per sqrt(t-tcrit) at fold",sp.sqrt(-2*Jt/Hss)),
                     ("s split per sqrt(Lcrit-L) at fold",sp.sqrt(2*HL/Hss))]:
        print(name, sp.simplify(val), float(val))


    contrast = sp.Rational(4,3)*Jt*sp.sqrt(-2*Jt/Hss)
    contrast *= R(80,9)*sp.sqrt(L0)*b2/(2*D.subs({s:1,L:L0})**2)
    print("Predicted contrast/F^3", float(contrast))


def gas():
    pi = np.pi
    g = .64
    def f(K):
        return (np.log(pi*K/2)+2/(pi*K)-1)/(2*pi*pi)
    lam = pi**2/4
    K0 = brentq(lambda K: np.exp(-2*lam*K)-f(K),2/pi,2,xtol=1.e-15)
    Dc = np.log(380/g)
    Kmax = Dc/(2*pi)
    print("lambda, K0, Dc, Kmax, r:", lam,K0,Dc,Kmax,K0/Kmax)
    print("lambda_min, g_max:", -np.log(f(Kmax))/(2*Kmax),380*np.exp(-2*pi*K0))
    n, box, m = 3.e12, 33.e-6, 38.9637*atomic_mass
    mu = g*hbar**2*n/m
    cB = np.sqrt(mu/m)
    k = pi/box
    omega = cB*k
    print("T0 and mu/kB (nK):", 1.e9*2*pi*hbar**2*n/(m*kB*Dc),1.e9*mu/kB)
    print("k (1/um), cB (mm/s), fB (Hz), 1/omegaB (ms):",
          1.e-6*k,1.e3*cB,omega/(2*pi),1.e3/omega)
    print("Illustrative interval for tau (ms) at 1.5 and 0.8 times omegaB:",
          1.e3/(1.5*omega),1.e3/(.8*omega))


def correlation():
    """Integrate the imaginary part of the linear resolvent in Section 4.

    Use the induced measure in frequency, including the factor 2*omega/pi.
    The input has three relaxation times. Test two different wave numbers.
    """
    from scipy.integrate import quad
    A, B, C, alpha = 1.8, 1.2, 1.1, .6
    times = np.array([.08, .9, 6.])
    weights = np.array([.2, .5, .3])
    kernel = np.array([[A, np.sqrt(B*(A-C))], [np.sqrt(B*(A-C)), B]])
    for wave in (.7, 1.8):
        def integrand(omega, n):
            h = weights @ (1/(1-1j*omega*times))
            matrix = wave**2*kernel - omega**2*np.diag([1, 1+alpha*h])
            g = np.linalg.solve(matrix, [1., 0.])[0]
            return 2/np.pi*omega*g.imag*(omega/wave)**(2*n)

        def moment(n):
            return quad(integrand, 0, np.inf, args=(n,), limit=300,
                        epsabs=2.e-11, epsrel=2.e-11)[0]
        inv2, inv1, mass, mean, m2 = map(moment, range(-2, 3))
        v, w = m2-mean**2, inv2-inv1**2
        corr = (1-mean*inv1)/np.sqrt(v*w)
        computed = np.array([mass, mean, inv1, v, w, corr])
        exact = np.array([1., A, 1/C, (A-C)*B, (A-C)*(1+alpha)/(B*C**2),
                          -1/np.sqrt(1+alpha)])
        error = np.max(np.abs(computed-exact))
        print("Three times, k, Corr, max absolute error", wave, corr, error)
        assert error < 1.e-9


if __name__ == "__main__":
    example()
    fold()
    gas()
    correlation()
