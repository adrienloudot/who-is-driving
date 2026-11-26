# Who's driving? Inverse optimal control of lane changes

![Observed car vs ghost car driven by the identified cost](figures/lane_changes.gif)

Three simulated drivers (cautious, normal, sporty) change lanes on a highway. Driving styles
can be modelled as cost functions and learned from demonstrations (Kuderer et al., 2015). Only
their sampled, noisy trajectories are observed. This project recovers the weights of each driver's
quadratic cost by inverse optimal control, then replays the maneuver with the recovered cost.
It also measures how the time discretization of the adjoint equation biases the recovered cost.

## Problem
Linear single-track (bicycle) model at constant speed (Rajamani, 2012, ch. 2), state
x = (e_y, psi, v_y, r), steering input u = delta:  dx/dt = A x + B u.
Full derivation of A, B from the vehicle parameters: [docs/model.md](docs/model.md).

Each driver minimizes, over a finite horizon T and without terminal cost,

    J = ∫_0^T ( e_y² + q_psi psi² + q_r r² + rho u² ) dt.

Unknowns: theta = (q_psi, q_r, rho). The cost is only identifiable up to a positive factor,
since (aQ, a·rho) gives the same optimal feedback for any a > 0 (see e.g. Cao et al., 2025);
the scale is fixed by the weight on e_y.

## Method
Pontryagin's conditions: -p' = A^T p + Q x, p(T) = 0, rho u + B^T p = 0.
The costate is linear in Q, p = p_y + q_psi p_psi + q_r p_r, where each p_i solves an adjoint
equation driven by one observed state. Stacking the stationarity condition over all samples
gives a non-negative least-squares problem with three unknowns. No derivative of the noisy
data is needed. This follows the approach of Johnson et al. (2013), which minimizes the residual
of the first-order optimality conditions along observed trajectories. For continuous-time
finite-horizon inverse LQ problems, see Li et al. (2020).

## Numerical scheme
The adjoint equation is discretized by finite elements in time, and two schemes are compared:
dG(0) (upwind, equivalent to implicit Euler, order 1) and cG(1) (continuous P1, equivalent to
Crank-Nicolson, order 2); see Eriksson et al. (1996). The orders are
checked numerically, both on a manufactured solution (`tests/test_adjoint.py`) and on the
identification error itself (`scripts/convergence.py`, see Results).

## Results

### Ghost-car replay
For each driver, the cost is identified from one set of noisy, 20 Hz samples (cG1 scheme,
8 pooled maneuvers), then replayed from the same initial condition (`scripts/replay.py`,
`scripts/animate.py`). The identified cost reproduces the observed path to within an RMS
lateral-position gap of 4.0 mm at 20 Hz and 0.6 mm at 100 Hz (worst driver over 8 maneuvers,
realistic sensor noise) on a 3.5 m lane change, so at the true scale shown in the GIF above the
two cars are visually indistinguishable: the right-hand column plots the e_y(t) gap in
millimetres instead, since that is the only way to actually see the residual error.

### Convergence of the adjoint scheme
![Identification error vs timestep](figures/convergence_h.png)

Averaged over the 3 drivers, noiseless (`scripts/convergence.py`, `figures/convergence.csv`):

| h [s] | dG0, no noise | cG1, no noise | dG0, with noise (mean +/- std, 30 draws) | cG1, with noise (mean +/- std, 30 draws) |
|---|---|---|---|---|
| 0.2000 | 1.812 | 0.919 | 1.404 +/- 0.026 | 0.632 +/- 0.015 |
| 0.1000 | 1.069 | 0.386 | 0.809 +/- 0.018 | 0.244 +/- 0.025 |
| 0.0500 | 0.556 | 0.119 | 0.425 +/- 0.025 | 0.076 +/- 0.032 |
| 0.0250 | 0.276 | 0.032 | 0.215 +/- 0.021 | 0.026 +/- 0.019 |
| 0.0125 | 0.136 | 0.008 | 0.104 +/- 0.019 | 0.017 +/- 0.011 |

(relative error on theta). The asymptotic order measured on the two finest, noiseless steps is
**1.02 for dG0** and **1.97 for cG1** (the slope over the full range, 0.94 and 1.73, is pulled
down by the pre-asymptotic regime at the coarsest h), matching the implicit-Euler / Crank-Nicolson
theory. With noise, the error keeps decreasing over the tested range, but the standard deviation
on cG1 grows noticeably at the finest step: the noise floor on rho (see Limitations) is not far
below h = 0.0125 s.

### Fingerprint: identified vs true weights
![Identified cost weights vs true weights](figures/fingerprint.png)

(cG1, 30 noisy draws, `figures/fingerprint.csv`). q_psi and q_r are recovered almost exactly at
both rates for all three drivers. rho (steering effort) is the weight most sensitive to sensor
noise, as expected from the errors-in-variables bias discussed below:

| driver | rate | rho, true | rho, identified (mean +/- std) |
|---|---|---|---|
| cautious | 20 Hz | 4.00 | 5.20 +/- 0.25 |
| cautious | 100 Hz | 4.00 | 4.19 +/- 0.14 |
| normal | 20 Hz | 1.00 | 1.09 +/- 0.02 |
| normal | 100 Hz | 1.00 | 1.00 +/- 0.02 |
| sporty | 20 Hz | 0.15 | 0.18 +/- 0.01 |
| sporty | 100 Hz | 0.15 | 0.15 +/- 0.01 |

## Limitations
- **Synthetic data only.** The three "drivers" are LQ-optimal by construction; a real driver's
  behaviour need not fit a quadratic cost at all, let alone this one.
- **Linear bicycle model, small-angle, constant vx.** Breaks down under hard braking, combined
  slip, or very aggressive maneuvers where the tyres leave the linear range.
- **Diagonal cost, no cross terms, and v_y is not weighted** (nearly collinear with q_r at this
  vx, confirmed on a prototype: adding q_vy made the regression ill-conditioned without
  improving the fit).
- **rho is biased by sensor noise** (errors-in-variables: the regressor itself, Bᵗp_psi and
  Bᵗp_r, is built from noisy states), unlike q_psi and q_r which stay accurate even at 20 Hz.
  The Fingerprint table above quantifies it: up to 30% high for cautious at 20 Hz, falling to
  about 5% at 100 Hz.
- **No terminal cost assumed.** If a real driver also optimizes, say, an exact lane-centering
  constraint at a fixed horizon, the recovered theta would be biased; nothing in the current
  pipeline detects that model mismatch.
- **Reference trajectories use a very fine solver** (rtol = 1e-11) so that the measured
  convergence orders reflect the adjoint scheme only, not a real-time state estimator's own
  error.

## Run
```bash
pip install -e ".[dev]"
pytest -q
python scripts/quickstart.py      # table of identified weights + figures/paths.png
python scripts/convergence.py     # figures/convergence.csv, figures/convergence_h.png
python scripts/fingerprint.py     # figures/fingerprint.csv, figures/fingerprint.png
python scripts/replay.py          # ghost-car trajectory RMS error (printed, no file)
python scripts/animate.py         # figures/lane_changes.gif
```

## References
- R. Rajamani, *Vehicle Dynamics and Control*, 2nd ed., Springer, 2012.
  [doi:10.1007/978-1-4614-1433-9](https://doi.org/10.1007/978-1-4614-1433-9)
- M. Johnson, N. Aghasadeghi, T. Bretl, Inverse optimal control for deterministic
  continuous-time nonlinear systems, *IEEE CDC*, 2013.
  [doi:10.1109/CDC.2013.6760325](https://doi.org/10.1109/CDC.2013.6760325)
- Y. Li, Y. Yao, X. Hu, Continuous-time inverse quadratic optimal control problem,
  *Automatica*, 2020.
  [doi:10.1016/j.automatica.2020.108977](https://doi.org/10.1016/j.automatica.2020.108977)
- Y. Cao, Y. Li, Z. Zou, X. Hu, Inverse continuous-time linear quadratic regulator: from
  control cost matrix to entire cost reconstruction, arXiv:2510.04083, 2025.
  [arxiv.org/abs/2510.04083](https://arxiv.org/abs/2510.04083)
- K. Eriksson, D. Estep, P. Hansbo, C. Johnson, *Computational Differential Equations*,
  Cambridge University Press, 1996. ISBN 978-0-521-56738-1.
- M. Kuderer, S. Gulati, W. Burgard, Learning driving styles for autonomous vehicles from
  demonstration, *IEEE ICRA*, 2015.
  [doi:10.1109/ICRA.2015.7139555](https://doi.org/10.1109/ICRA.2015.7139555)
