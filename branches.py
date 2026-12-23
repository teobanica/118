"""Optional check of multiple periodic responses at the same force.

The initial values are rounded numerical seeds. Each is refined by shooting
the full quintic equations and their first variations over one drive period.
No completeness or uniqueness of the computed set of periodic states is assumed.
The example is dimensionless, outside the small-displacement range.
"""
from math import cos, sin, pi
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

F, omega = .1, .7994
period = 2*pi/omega
seeds = [[-1.990, 1.199, 2.109, -1.212, .031],
         [-59.10536, 13.66354, 59.24235, -13.57366, -1.28287],
         [187.21648, 29.44341, -187.28386, -29.31058, -2.06452]]


def rhs(t, z):
    x, u, y, v, p = z[:5]
    dp = v-p+p**3-p**5
    k = 1-3*p**2+5*p**4
    jac = np.array([[0,1,0,0,0],[-1.445,0,-.805,0,0],[0,0,0,1,0],
                    [-.805,0,-1.445,-.1,.1*k],[0,0,0,1,-k]])
    dz = np.empty_like(z)
    dz[:5] = [u, F*cos(omega*t)-1.445*x-.805*y, v,
              -.805*x-1.445*y-.1*dp, dp]
    dz[5:30] = (jac@z[5:30].reshape(5,5)).ravel()
    dz[30:] = [x*sin(omega*t)*omega/(pi*F), .2*dp**2/(period*F**2*omega)]
    return dz


def advance(z0, tol):
    z = np.r_[z0, np.eye(5).ravel(), 0., 0.]
    sol = solve_ivp(rhs, (0.,period), z, method='DOP853', atol=tol, rtol=tol)
    if not sol.success:
        raise RuntimeError(sol.message)
    w = sol.y[:,-1]
    return w[:5]-z0, w[5:30].reshape(5,5), w[30], w[31]


def refine(seed, tol):
    def equations(z0):
        mismatch, M, _, _ = advance(z0, tol)
        return mismatch, M-np.eye(5)
    z = root(equations, seed, jac=True, tol=1.e-11).x
    mismatch, M, response, loss = advance(z,tol)
    defect = np.linalg.norm(mismatch, np.inf)
    radius = np.max(np.abs(np.linalg.eigvals(M)))
    assert defect < 1.e-8 and abs(response-loss)<1.e-4
    print(f'{tol:.0e} {response:14.8f} {loss:14.8f} {radius:12.9f} {defect:.2g}')
    return z


if __name__ == '__main__':
    print("tol         response     dissipation   radius    defect")
    for seed in seeds:
        z = refine(seed, 1.e-10)
        refine(z, 1.e-12)
