"""Nonlinear periodic-orbit check for the two sound peaks.

Run with Python 3, NumPy and SciPy: python3 shoot.py
The five physical variables are divided by F. At F=0 this gives the
linear response by continuous extension. Time is parametrized by q=omega*t.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar, root

a = c = (0.8**2 + 1.5**2)/2
b = (1.5**2 - 0.8**2)/2
alpha, tau, gamma = 0.1, 1., 1.
# State ordering: x, dx/dt, y, dy/dt, p
J0 = np.array([[0, 1, 0, 0, 0], [-a, 0, -b, 0, 0],
               [0, 0, 0, 1, 0], [-b, 0, -c, -alpha/tau, alpha/tau],
               [0, 0, 0, 1/tau, -1/tau]])
force = np.eye(5)[1]


def harmonic(w):
    return np.linalg.solve(-1j*w*np.eye(5) - J0, force)


def period(u, F, tol):
    """Return periodicity residuals, peak equation, height and stability."""
    w, z0 = u[0], u[1:]
    g = gamma*F**2

    def rhs(q, Y):
        # Column 0 is the solution, columns 1:6 its derivatives with
        # respect to the initial state, and column 6 its partial w derivative.
        z = Y.reshape(6, 7)[:5]
        p = z[4, 0]
        r = g*p*p
        dz = J0 @ z
        dz[1, 0] += np.cos(q)
        extra = r*(3-5*r)/tau*z[4]
        extra[0] = r*(1-r)*p/tau
        dz[4] += extra
        dz[3] -= alpha*extra
        dz /= w
        dz[:, 6] -= dz[:, 0]/w
        # Last row integrates the sine coefficient and its derivatives.
        return np.r_[dz.ravel(), z[0]*np.sin(q)/np.pi]

    Y0 = np.zeros((6, 7))
    Y0[:5, 0] = z0
    Y0[:5, 1:6] = np.eye(5)
    sol = solve_ivp(rhs, (0, 2*np.pi), Y0.ravel(), method='DOP853',
                    rtol=tol, atol=tol)
    if not sol.success:
        raise RuntimeError(sol.message)
    Y = sol.y[:, -1].reshape(6, 7)
    M = Y[:5, 1:6]
    z0_w = np.linalg.solve(np.eye(5)-M, Y[:5, 6])
    derivative = Y[5, 6] + Y[5, 1:6] @ z0_w
    return (Y[:5, 0]-z0, derivative, Y[5, 0], max(abs(np.linalg.eigvals(M))))


def peak(u, F, tol):
    def equations(v):
        residual, slope, _, _ = period(v, F, tol)
        return np.r_[residual, slope/1.e4]

    u = root(equations, u, tol=1.e-11).x
    residual, slope, height, radius = period(u, F, tol)
    assert np.linalg.norm(residual) < 1.e-8 and abs(slope) < 1.e-5
    assert radius < 1
    # Verify both slopes locally on the continued periodic branch.
    for sign in (-1, 1):
        w = u[0] + sign*1.e-5
        def state(z):
            return period(np.r_[w, z], F, tol)[0]
        z = root(state, u[1:], tol=1.e-11).x
        residual, slope, value, _ = period(np.r_[w, z], F, tol)
        assert np.linalg.norm(residual) < 1.e-8
        assert sign*slope < 0 and value < height
    return u, height, radius


def scan(tol):
    data = []
    for bounds in ((0.65, 1.), (1.25, 1.65)):
        w = minimize_scalar(lambda x: -harmonic(x)[0].imag,
                            bounds=bounds, method='bounded').x
        u = np.r_[w, harmonic(w).real]
        rows = []
        for F in (0., .001, .002, .005, .01):
            u, height, radius = peak(u, F, tol)
            rows.append((F, u[0], height, radius))
        data.append(rows)
    return np.array(data)


def fixed_frequencies(tol=1.e-12):
    """Proposition 10.1 at each eigenfrequency of the conservative matrix.

    As in period(), the integrated state is divided by F. A fresh integration
    computes the mean square of the remaining harmonics of dp/dt divided by F.
    """
    Fbox = (4/np.pi**2)*.074*33.e-6/(2.2584864353987624e-3)**2
    eigenvalues, vectors = np.linalg.eigh([[a, b], [b, c]])
    print('Fixed conservative frequencies. Density limit 4/pi =', 4/np.pi)
    for omega, (v, w) in zip(np.sqrt(eigenvalues), vectors.T):
        linear = tau*(v/w)**2/(alpha*omega)
        assert abs(linear-harmonic(omega)[0].imag) < 1.e-10
        print(f'omega = {omega:.6f}, A0 = {linear:.9f}, '
              f'Fbox A0 = {Fbox*linear:.8f}')
        assert Fbox*linear > 4/np.pi
        z = harmonic(omega).real
        for F in (.005, .01):
            def mismatch(state):
                return period(np.r_[omega, state], F, tol)[0]

            z = root(mismatch, z, tol=1.e-11).x
            residual, _, value, _ = period(np.r_[omega, z], F, tol)
            assert np.linalg.norm(residual, np.inf) < 1.e-9

            def check(phase, Y):
                x, dx, y, dy, p = Y[:5]
                r = gamma*(F*p)**2
                dp = (dy-p*(1-r+r*r))/tau
                C = np.cos(phase)
                rest = dp - (v/(alpha*w))*C
                return [dx/omega, (C-a*x-b*y)/omega,
                        dy/omega, (-b*x-c*y-alpha*dp)/omega, dp/omega,
                        rest*C/np.pi, rest*np.sin(phase)/np.pi,
                        rest**2/(2*np.pi)]

            sol = solve_ivp(check, (0., 2*np.pi), np.r_[z, 0., 0., 0.],
                            method='DOP853', atol=tol, rtol=tol)
            assert sol.success
            cosine, sine, mean_square = sol.y[5:, -1]
            assert max(abs(cosine), abs(sine)) < 1.e-9
            extra = 2*alpha*tau*mean_square/omega
            assert value >= linear-1.e-9 and abs(value-linear-extra) < 1.e-9
            print(f'  F = {F:g}, AF-A0 = {value-linear:.10g}, '
                  f'extra absorption from higher harmonics = {extra:.10g}')


if __name__ == '__main__':
    coarse = scan(1.e-9)
    fine = scan(1.e-12)
    print('F        omega_peak    Im(X/F)     Floquet radius    shift/F^2')
    for rows in fine:
        w0 = rows[0, 1]
        for F, w, H, r in rows:
            shift = (w-w0)/F**2 if F else np.nan
            print(f'{F:.3f}  {w:.11f}   {H:10.6f}    {r:.7f}      {shift: .8f}')
        print()
    print('Maximum changes from 1e-9 to 1e-12, frequency and height:',
          np.max(abs(fine-coarse), axis=(0, 1))[1:3])
    fixed_frequencies()
