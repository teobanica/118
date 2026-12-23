# Sound speeds in a driven gas of potassium atoms

**Codex 6.3 and Teo 2.2** (December 2026)

[Read the paper](118.pdf) (30 pages) · [LaTeX source](118.tex) · [Code and numerical checks](code118/README.md)

## Can a stronger probe reveal a second sound peak?

Tilt a flat box of potassium-39 atoms back and forth and follow the center of mass. At which frequencies does the gas respond most strongly? And if we double the force, will we find the same resonances?

We study a planar Bose gas in which bound vortex pairs take time to respond to the relative motion of the two fluids. In our nonlinear model, increasing the force can create a second peak. The original peak moves down in frequency and the new one moves up. We construct examples at arbitrarily weak coupling by bringing the two conservative frequencies close together.

## How much can we learn from six readings?

In the single relaxation time model, the linear absorption has at most two peaks. Suppose a detector with unknown constant gain gives a reading $Y(\omega)$ at frequency $\omega$. Set

$$
s=\omega^2,\qquad R(s)=\frac{\omega^3}{Y(\omega)}.
$$

Then $R$ is a polynomial of degree five. [Theorem 5.1](118.pdf#page=13) shows that six exact readings at distinct positive frequencies determine the five linear parameters and the gain. Five readings always leave a continuous family of possibilities. With noisy readings, the choice of frequencies matters. The [reconstruction test](code118/recovery.py) compares sampling both resonances with sampling only near the lower one.

## Where does the model reach its limits?

At either conservative frequency, the normalized absorption of a periodic response is bounded below by its weak-force limit. In our example the response at a fixed frequency rises slightly even as the nearby maximum falls.

At the nominal experimental force, our illustrative parameters violate the density bound for a single spatial mode. [Proposition 10.1](118.pdf#page=28) shows why changing the nonlinear polarization law alone cannot repair this discrepancy while keeping the linear parameters fixed.

The [computation guide](code118/README.md) explains how to reproduce the tables and figures. The numerical examples test the model. We did not fit experimental spectra.

