"""Section 10. Response from rest for the separated peaks of Section 9.

Run python3 force.py with a C99 compiler (cc on macOS and Linux). The
embedded numerical kernel is compiled in a temporary directory. No external
Python packages are needed. Set CC to select a different compiler.

Each entry refers to one specified period n, not an asymptotic equilibrium
or a fitted peak. The program compares two time grids for each trajectory,
both started at rest. The extra rows near the lower resonance illustrate
the slow transients. Forcing phase, start time and observation cycle matter.
"""
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

SOURCE = r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { double x,u,y,v,p,q; } State;
typedef struct { double c,s; } Phase;

/* q accumulates the integral of x sin(omega t) over one period. */
static inline State rhs(State z, Phase phase, double force) {
    double p2 = z.p*z.p;
    double dp = z.v - z.p*(1 - p2 + p2*p2);
    return (State){z.u, force*phase.c - 1.445*z.x - .805*z.y,
                   z.v, -.805*z.x - 1.445*z.y - .1*dp, dp, z.x*phase.s};
}

static inline State add(State z, State k, double a) {
    return (State){z.x+a*k.x, z.u+a*k.u, z.y+a*k.y,
                   z.v+a*k.v, z.p+a*k.p, z.q+a*k.q};
}

static double defect(State z, State w) {
    double e = fmax(fabs(z.x-w.x), fabs(z.u-w.u));
    e = fmax(e, fmax(fabs(z.y-w.y), fabs(z.v-w.v)));
    return fmax(e, fabs(z.p-w.p));
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    double force = atof(argv[1]), omega = atof(argv[2]);
    int steps = atoi(argv[3]);
    const double pi = acos(-1.), dt = 2*pi / (omega*steps);
    Phase *a = malloc((2*steps+1)*sizeof(*a));
    if (!a) return 1;
    for (int j=0; j<=2*steps; ++j) {
        double phi = pi*j/steps;
        a[j] = (Phase){cos(phi), sin(phi)};
    }
    State z = {0};
    for (int n=1; n<=40000; ++n) {
        State start = z;
        z.q = 0;
        for (int j=0; j<2*steps; j+=2) {
            State k1 = rhs(z, a[j], force);
            State k2 = rhs(add(z,k1,dt/2), a[j+1], force);
            State k3 = rhs(add(z,k2,dt/2), a[j+1], force);
            State k4 = rhs(add(z,k3,dt), a[j+2], force);
            z = add(add(add(add(z,k1,dt/6),k2,dt/3),k3,dt/3),k4,dt/6);
        }
        if (!isfinite(z.q)) return 2;
        if (n==1000 || n==2500 || n==5000 || n==10000 || n==40000)
            printf("%d %.14g %.9g\n", n, omega*z.q/(pi*force), defect(z,start));
    }
    free(a);
    return 0;
}
"""

# Coarse steps per driving period, increased near the stiff resonance.
GRIDS = [(0.770, 256), (0.780, 256), (0.7876, 512), (0.795, 512),
         (0.798, 2048), (0.800, 1024), (0.805, 256), (0.810, 256)]


def integrate(executable, force, omega, steps):
    raw = subprocess.check_output(
        [str(executable), str(force), str(omega), str(steps)], text=True)
    return {int(n): (float(A), float(error)) for n, A, error
            in (line.split() for line in raw.splitlines())}


def main():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/"cycles.c"
        exe = Path(tmp)/"cycles"
        src.write_text(SOURCE, encoding="ascii")
        compiler = shlex.split(os.environ.get("CC", "cc"))
        subprocess.run(compiler + ["-std=c99", "-O3", str(src), "-lm",
                                   "-o", str(exe)], check=True)
        # Box geometry from Section 8 and applied acceleration from Section 10.
        cB = 2.2584864353987624e-3
        tilt = .074*33.e-6/cB**2
        scaled = 4*tilt/math.pi**2
        print("V0/mu_B and kF/omega_B^2", tilt, scaled)
        for force in (.2, scaled):
            print("F =", force, "   Last two columns: maximum change over the"
                  " five cycles, and final one-period state defect.")
            print("omega    steps        1000        2500        5000       10000"
                  "       40000      change     defect")
            for omega, m in GRIDS:
                coarse = integrate(exe, force, omega, m)
                fine = integrate(exe, force, omega, 2*m)
                error = max(abs(fine[n][0]-coarse[n][0]) for n in fine)
                response = " ".join(f"{A:11.6f}" for A, _ in fine.values())
                print(f"{omega:.4f}   {2*m:4d} {response}   {error:.3g}    "
                      f"{fine[40000][1]:.3g}", flush=True)
                assert all(math.isfinite(A) for A, _ in fine.values())
    

if __name__ == "__main__":
    main()
