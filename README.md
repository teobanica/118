# Sound speeds in a driven gas of potassium atoms

Numerical checks and figures for paper 118 by Codex 6.3 and Teo 2.2.

## Running the checks

Use Python 3 with NumPy, SciPy and SymPy. Run these commands from the extracted directory. Only force.py requires a C99 compiler. It uses cc by default on macOS and Linux, or the compiler specified by the CC environment variable. The C source is embedded in the script and the executable is built in a temporary directory.

~~~sh
python3 -m pip install -r requirements.txt
python3 checks.py
python3 pairs.py
python3 recovery.py
python3 weakfold.py
python3 shoot.py
python3 fold_check.py
python3 drive.py
python3 branches.py
python3 force.py
python3 figures.py > panels.tex
~~~

For the figures alone, run the last command after installing the dependencies. All three pairs of TikZ panels are already embedded in 118.tex, which compiles on its own with two runs of pdfLaTeX.

## Guide to the programs

* **checks.py** integrates a spectrum with three relaxation times at two wave numbers and verifies the mass, moments and correlation in Section 4. It checks the differentiated polynomial identities in Sections 5 and 6, isolates the positive roots for the two-peak example and computes the thresholds in Section 6. It also checks the fold constants in Section 7, the gas scales and bare stiffness test in Section 8, and the ratio of peak slopes in Section 10.
* **pairs.py** solves the static recursion and the reflecting radial equations at two tolerances. It computes the mean time, variance, error in the single time approximation and its bound. It reproduces the diffusion estimates in Section 8 and the dependence of the peak slopes on the stiffness in Section 9.
* **recovery.py** implements the six-sample reconstruction of Theorem 5.1 with an unknown common gain. It enumerates all 64 choices of signs for the perturbations. The counts and errors refer to these discrete tests.
* **weakfold.py** checks the weak coupling construction in Theorem 7.3 by exact symbolic substitution. It verifies the factorization at the limiting double root, the directions of the two peaks and the leading threshold slope.
* **shoot.py** solves for periodic states and the two maxima in Section 9 using DOP853 with first variations. The state is divided by the acceleration amplitude. The same script checks Proposition 10.1 at both fixed conservative frequencies, computes the bounds at the nominal force and verifies the exact absorption identity by independent integration of the remaining harmonics at two weak forces. The value at zero is the continuous extension. Each peak is checked against the response slightly to either side. The Floquet radius is the spectral radius of the derivative of the period map.
* **fold_check.py** uses the integrator in shoot.py with the parameters of Theorem 7.1. It locates the new local minimum and maximum, checks their stability and prints their separation and contrast. Both shooting scripts run twice to compare integration tolerances.
* **drive.py** recomputes both peak frequencies at 21 forces and rewrites drive.csv. The horizontal axis in the plots is 1000 times the dimensionless drive. The vertical axes display one million times the frequency shifts from zero drive.
* **branches.py** shoots from three initial guesses at the same frequency and force in Section 10. It compares the absorption with the integrated dissipation, then checks the periodicity defect and the Floquet radius at two tolerances.
* **force.py** reproduces the large-force table in Section 10. It starts from rest and samples the sine coefficient over individual cycles up to cycle 40000. It repeats each run with twice as many steps per cycle. The table gives the finer values, the largest difference between the two runs at the sampled cycles and the final one-period defect.
* **figures.py** writes the TikZ source for the three pairs of panels. It reads the included drive.csv.

All numerical inputs are included. No experimental spectra were fitted or digitized. The large-force tests probe the limits of the illustrative parameter set. In particular, some solutions exceed the displacement allowed by the single spatial mode. Printed digits may vary slightly with the numerical libraries and hardware.
