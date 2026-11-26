"""Replay check: re-simulate each driver with its *identified* cost and measure how far
the resulting 'ghost' trajectory drifts from the true one.

For each driver: identify theta from sampled (noisy) data pooling all maneuvers, build a Driver
with q = Identification.q() and rho = theta[2], re-simulate it from the *same* initial
conditions as the true trajectory, and report the RMS lateral-position error e_y(t) - e_y_ghost(t)
over the horizon, averaged over maneuvers. This is the numerical check behind the ghost-car
animation (scripts/animate.py).

Run:  python scripts/replay.py
"""
import numpy as np

from whoisdriving import DRIVERS, bicycle_matrices, generate, identify, sample
from whoisdriving.data import T_HORIZON, initial_conditions
from whoisdriving.lq import Driver, simulate

A, B = bicycle_matrices()
x0s = initial_conditions(8, seed=1)
data = generate(A, B, n_maneuvers=8)
t = np.linspace(0.0, T_HORIZON, 501)

print(f"{'h':>6} {'noise':>6} {'driver':9s} {'rms e_y [m]':>12} {'max e_y [m]':>12}")
for h in (0.05, 0.01):
    for noise in (0.0, 1.0):
        for name, drv in DRIVERS.items():
            rng = np.random.default_rng(0)
            trajs = data[name]
            samples = [sample(tr, h, noise, rng) for tr in trajs]
            res = identify(A, B, samples, h, "cG1")
            ghost = Driver(f"{name}-ghost", res.q(), res.theta[2])

            errs = []
            for x0, tr in zip(x0s, trajs):
                tr_ghost = simulate(A, B, ghost, x0, T_HORIZON)
                errs.append(tr.x(t)[:, 0] - tr_ghost.x(t)[:, 0])
            errs = np.concatenate(errs)
            rms = float(np.sqrt(np.mean(errs**2)))
            print(f"{h:6.2f} {noise:6.1f} {name:9s} {rms:12.4f} {np.abs(errs).max():12.4f}")
