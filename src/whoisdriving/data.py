"""Synthetic drivers, maneuvers, sampling and sensor noise."""
from __future__ import annotations

import numpy as np

from .lq import Driver, Trajectory, simulate

T_HORIZON = 10.0      # [s] long horizon, so the maneuver is over well before T (no terminal cost)
LANE_WIDTH = 3.5      # [m]

# q = (q_y, q_psi, q_vy, q_r). Convention: q_y = 1 (scale), q_vy = 0 (not identifiable with q_r).
DRIVERS = {
    "cautious": Driver("cautious", np.array([1.0, 0.5, 0.0, 3.0]), 4.0),
    "normal":   Driver("normal",   np.array([1.0, 0.3, 0.0, 0.3]), 1.0),
    # q_r tuned so that peak lateral acceleration vx*|r| stays below the linear tyre range
    # (~4 m/s^2), with a safety margin: 3.68 m/s^2 over 8 maneuvers (see data.py sweep notes).
    "sporty":   Driver("sporty",   np.array([1.0, 0.05, 0.0, 0.12]), 0.15),
}

# Sensor noise standard deviations (states): e_y [m], psi [deg], v_y [m/s], r [deg/s]
NOISE_STATES = np.array([0.05, 0.1, 0.02, 0.1])
# Road-wheel steering angle [deg]; steering sensors are precise (wheel angle / steering ratio)
NOISE_STEER = 0.01


def initial_conditions(n_maneuvers: int, seed: int = 1) -> list[np.ndarray]:
    """Alternate left/right lane changes, with random heading and yaw rate for excitation."""
    rng = np.random.default_rng(seed)
    return [np.array([(-1) ** j * LANE_WIDTH, rng.normal(0, 1.0), rng.normal(0, 0.2), rng.normal(0, 1.0)])
            for j in range(n_maneuvers)]


def generate(A, B, drivers=DRIVERS, n_maneuvers: int = 8, seed: int = 1,
             T: float = T_HORIZON) -> dict[str, list[Trajectory]]:
    x0s = initial_conditions(n_maneuvers, seed)
    return {name: [simulate(A, B, d, x0, T) for x0 in x0s] for name, d in drivers.items()}


def sample(traj: Trajectory, h: float, noise_scale: float = 0.0, rng=None,
           noise_states=NOISE_STATES, noise_steer=NOISE_STEER):
    """Sample a trajectory on the uniform grid t_k = k h, k = 0..N, with optional noise.

    Returns (t, X, U) with X of shape (N+1, 4) and U of shape (N+1,).
    """
    N = int(round(traj.T / h))
    if not np.isclose(N * h, traj.T):
        raise ValueError("h must divide the horizon T")
    t = np.linspace(0.0, traj.T, N + 1)
    X, U = traj.x(t), traj.u(t)
    if noise_scale > 0:
        rng = rng if rng is not None else np.random.default_rng()
        X = X + noise_scale * rng.normal(size=X.shape) * noise_states
        U = U + noise_scale * noise_steer * rng.normal(size=U.shape)
    return t, X, U
