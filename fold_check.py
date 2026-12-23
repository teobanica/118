"""Nonlinear shooting near the fold. Run python3 fold_check.py beside shoot.py."""
import numpy as np
from scipy.optimize import root
import shoot


def parameters():
    """Select the fold example for the in-memory shooting module."""
    a, b, c = 1., 4/3, 73/9
    alpha, tau = 80/9, np.sqrt(7/15)
    shoot.a, shoot.b, shoot.c = a, b, c
    shoot.alpha, shoot.tau, shoot.gamma = alpha, tau, 1.
    shoot.J0 = np.array([[0, 1, 0, 0, 0], [-a, 0, -b, 0, 0],
                         [0, 0, 0, 1, 0], [-b, 0, -c, -alpha/tau, alpha/tau],
                         [0, 0, 0, 1/tau, -1/tau]])


def stationary(F, sign, tol):
    # sign -1 for the new minimum, +1 for the new maximum.
    def equations(v):
        residual, slope, _, _ = shoot.period(v, F, tol)
        return np.r_[residual, slope]

    w = np.sqrt(1 + sign*0.11*F)
    initial = np.r_[w, shoot.harmonic(w).real]
    u = root(equations, initial, tol=1.e-11).x
    residual, slope, height, radius = shoot.period(u, F, tol)
    s = u[0]**2
    assert sign*(s-1) > 0 and radius < 1
    assert np.linalg.norm(residual) < 1.e-9 and abs(slope) < 1.e-9
    for side in (-1, 1):
        wn = np.sqrt(s + side*.02*F)

        def state(z):
            return shoot.period(np.r_[wn, z], F, tol)[0]

        z = root(state, u[1:], tol=1.e-11).x
        residual, sl, val, _ = shoot.period(np.r_[wn, z], F, tol)
        assert np.linalg.norm(residual) < 1.e-9
        assert side*sign*sl < 0 and sign*(val-height) < 0
    return s, height, radius


def scan(tol):
    data = []
    for F in (.01, .02, .04):
        s1, h1, r1 = stationary(F, -1, tol)
        s2, h2, r2 = stationary(F, 1, tol)
        data.append((F, s1, s2, (s2-s1)/(2*F), h2-h1, max(r1, r2)))
    return np.array(data)


if __name__ == '__main__':
    parameters()
    coarse = scan(1.e-10)
    fine = scan(1.e-12)
    print("F       s_min            s_max         split/(2F)    height gain      gain/F^3     max radius")
    for F, s1, s2, split, gain, radius in fine:
        print(f"{F:.2f}  {s1:.12f}  {s2:.12f}  {split:.10f}  {gain:.9e}  {gain/F**3:.8f}  {radius:.8f}")
    print("Predicted split/(2F) at zero:", 45/np.sqrt(169576))
    print("Maximum changes in s and height gain upon tightening tolerances:",
          np.max(abs(fine-coarse)[:,1:3]),np.max(abs(fine-coarse)[:,4]))
