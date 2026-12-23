"""Reproduce the two nonlinear peak curves of Section 9.

Run python3 drive.py from the directory containing shoot.py.
The generated drive.csv records normalized frequencies, before subtraction
of their respective zero-force limits. Printed digits retain precision for
the subtraction, without claiming matching physical accuracy.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
import shoot


def sweep(bounds, forces):
    """Continue one stable maximum with the full quintic constitutive law."""
    w = minimize_scalar(lambda x: -shoot.harmonic(x)[0].imag,
                        bounds=bounds, method="bounded").x
    state = np.r_[w, shoot.harmonic(w).real]
    rows = []
    for F in forces:
        # peak also verifies local slope signs and stability at every force.
        state, height, radius = shoot.peak(state, F, 1.e-12)
        rows.append((state[0], height, radius))
    return np.array(rows)


def main():
    forces = np.arange(21)/2000.
    low = sweep((.65, 1.), forces)
    high = sweep((1.25, 1.65), forces)
    assert np.all(np.diff(low[:, 0]) < 0)
    assert np.all(np.diff(high[:, 0]) > 0)
    data = np.column_stack((forces, low[:, 0], high[:, 0]))
    np.savetxt(Path(__file__).with_name("drive.csv"), data,
               fmt=["%.4f", "%.15f", "%.15f"], delimiter=",",
               comments="", header="F,lower,upper")
    print("Maximum Floquet radii", low[:, 2].max(), high[:, 2].max())
    print("Endpoint shifts", data[-1, 1:] - data[0, 1:])
    print("Initial shift coefficients at F = 0.0005",
          (data[1, 1:] - data[0, 1:])/forces[1]**2)


if __name__ == "__main__":
    main()
