"""Finite-cutoff vortex time, its variance and a direct frequency-domain check.

Run with Python 3, NumPy and SciPy. Lengths are in micrometres. We choose
eta = 2*pi*J and use the core diameter d = 1/sqrt(g*n). These are inputs
to an illustrative calculation, not parameters measured in potassium.
"""
import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq

pi = np.pi
box = 33.
d = 1/np.sqrt(.64*3.)
lam = pi**2/4
J0s = (1.1, 1.2, 1.22, 1.3, 1.4, 1.6)
# omega_B = (hbar/m) pi/(box*d). The conversion below gives omega_B times
# the basic time d^2/(2*D_v), multiplied by D_v/(hbar/m).
scale = pi*d/(2*box)
gx, gw = np.polynomial.legendre.leggauss(8)


def invariant(J):
    return (np.log(pi*J/2) + 2/(pi*J) - 1)/(2*pi**2)


def mean_over_pairs(sol, flow, func):
    """Eight-point Gauss quadrature on each adaptive collocation interval."""
    x = sol.x
    h = np.diff(x)/2
    pts = (x[:-1, None] + h[:, None]*(1+gx)).ravel()
    weight = (h[:, None]*gw).ravel()*flow.sol(pts)[1]**2
    return np.dot(weight, func(sol.sol(pts))) / weight.sum()


def moments(J0, R, tol):
    X = np.log(R/d)
    y0 = np.exp(-lam*J0)
    Jinf = brentq(lambda j: invariant(j)-invariant(J0)+y0**2, 2/pi, J0)

    def recursion(x, z):
        J, Y = z
        return [-4*pi**3*J**2*Y**2, (2-pi*J)*Y]

    flow = solve_ivp(recursion, (0, X), [J0, y0], method='DOP853',
                     dense_output=True, rtol=2.e-13, atol=1.e-16)
    assert flow.success
    JR = flow.sol(X)[0]
    assert abs(invariant(JR)-invariant(Jinf)-flow.sol(X)[1]**2) < 1.e-12

    def eta(x):
        return 2*pi*flow.sol(x)[0]

    def reflect(left, right):
        return np.r_[left[1::2], right[1::2]]

    # x = log(l/d). The operator in time units d^2/(2*D_v) is
    # L0 = exp(-2x)*[-d_x^2 + (eta-2)*d_x + eta].
    def static(x, z):
        u, ux = z
        q = eta(x)
        return np.vstack((ux, (q-2)*ux + q*u - np.exp(2*x)))

    mesh = np.linspace(0, X, 101)
    u = solve_bvp(static, reflect, mesh, np.zeros((2, len(mesh))), max_nodes=20000, tol=tol)
    assert u.success, u.message
    m = mean_over_pairs(u, flow, lambda z: z[0])
    var = mean_over_pairs(u, flow, lambda z: (z[0]-m)**2)
    # Solve (L0-i/m)g = L0(1) in real and imaginary parts. This probes
    # the frequency satisfying omega*tau_R = 1.
    def dynamic(x, z):
        a, ax, b, bx = z
        q, w = eta(x), np.exp(2*x)/m
        return np.vstack((ax, (q-2)*ax + q*(a-1) + w*b,
                          bx, (q-2)*bx + q*b - w*a))

    g = solve_bvp(dynamic, reflect, mesh, np.zeros((4, len(mesh))), max_nodes=20000, tol=tol)
    assert g.success, g.message
    response = mean_over_pairs(g, flow, lambda z: z[0]+1j*z[2])
    error = abs(response - 1/(1-1j))
    bound = var/(2*m*m)
    old_bound = 2/(m*eta(X)*np.exp(-2*X))**2
    assert error <= bound <= old_bound
    return np.array([pi*Jinf, pi*JR, J0/JR-1, m, var, bound, error, old_bound])


def sensitivity(tau, alpha):
    """Dimensionless example with the same K as in the two-peak test.

    The indicated tau and alpha are the only quantities varied. In particular
    this does not supply an equation of state for potassium.
    """
    s = np.polynomial.Polynomial([0., 1.])
    a, b = 1.445, .805
    P = (a-s)**2-b*b
    Q = P-alpha*s*(a-s)
    Z = s*(P*Q).deriv()-2*P*Q
    D = Q*Q+tau**2*s*P*P
    H = 3*D-2*s*D.deriv()
    peaks = sorted(x.real for x in H.roots() if abs(x.imag)<1.e-9
                   and x.real>0 and H.deriv()(x.real)<0)
    return [-3*b*b*np.sqrt(x)*Z(x)/(2*D(x)*H.deriv()(x)) for x in peaks]


def table(R):
    print(f'R = {R:.8f} um, log(R/d) = {np.log(R/d):.8f}')
    print('J0    pi*Jinf    pi*JR     delta      mean        variance   '
          'var_bound  error       old_bound   omegaB*tau at Drel=(.003, .01, 1)')
    for J0 in J0s:
        coarse, fine = (moments(J0, R, tol) for tol in (1.e-6, 1.e-9))
        # Compare absolute errors below unit scale and relative errors above.
        discrepancy = np.max(abs(coarse-fine)/np.maximum(1., abs(fine)))
        assert discrepancy < 1.e-6, discrepancy
        times = fine[3]*scale/np.array([.003, .01, 1.])
        print(f'{J0:.2f}  ', ' '.join(f'{a:.8g}' for a in np.r_[fine, times]),
              f'   check {discrepancy:.1e}')
        if R == box:
            # At the reference temperature T/T0 = 0.54, only conditionally.
            r = J0*.54*2*pi/np.log(380/.64)
            alpha = fine[2]/(1-r)
            for strength in [.1, alpha]:
                rates = sensitivity(times[1], strength)
                print('    Drel=.01, alpha', round(strength, 8),
                      'peak slopes for gamma=1', np.array(rates))


if __name__ == '__main__':
    print(f'd = {d:.10f} um, scale = {scale:.10f}')
    table(box)
    table(np.exp(3)*d)
    # A conditional conversion only, if omega_0 is set to omega_B.
    print('D_v/(hbar/m) corresponding to log scale -1.18, core d or 2d:',
          scale*np.exp(-2*1.18)*np.array([1., 4.]))
