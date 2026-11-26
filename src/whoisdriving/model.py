"""Linear single-track (bicycle) model for lateral vehicle dynamics.

State  x = (e_y [m], psi [deg], v_y [m/s], r [deg/s])
Input  u = delta [deg] (road-wheel steering angle)

Reference: R. Rajamani, Vehicle Dynamics and Control, 2nd ed., Springer 2012, ch. 2.
Small-angle assumptions, constant longitudinal speed vx. Angles are in degrees so that
the cost weights are of order one.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

DEG = np.pi / 180.0
STATE_NAMES = ("e_y [m]", "psi [deg]", "v_y [m/s]", "r [deg/s]")
N_STATES = 4


@dataclass(frozen=True)
class VehicleParams:
    m: float = 1500.0    # mass [kg]
    Iz: float = 2500.0   # yaw inertia [kg m^2]
    a: float = 1.2       # CoG to front axle [m]
    b: float = 1.6       # CoG to rear axle [m]
    Cf: float = 8.0e4    # front axle cornering stiffness [N/rad]
    Cr: float = 8.0e4    # rear axle cornering stiffness [N/rad]
    vx: float = 20.0     # longitudinal speed [m/s]


def bicycle_matrices(p: VehicleParams = VehicleParams()) -> tuple[np.ndarray, np.ndarray]:
    """Return (A, B) such that dx/dt = A x + B u, in the units given above."""
    a11 = -(p.Cf + p.Cr) / (p.m * p.vx)
    a12 = -p.vx - (p.a * p.Cf - p.b * p.Cr) / (p.m * p.vx)
    a21 = -(p.a * p.Cf - p.b * p.Cr) / (p.Iz * p.vx)
    a22 = -(p.a**2 * p.Cf + p.b**2 * p.Cr) / (p.Iz * p.vx)
    A = np.array([
        [0.0, p.vx * DEG, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, a11, a12 * DEG],
        [0.0, 0.0, a21 / DEG, a22],
    ])
    B = np.array([0.0, 0.0, p.Cf / p.m * DEG, p.a * p.Cf / p.Iz])
    return A, B


def lognorm(A: np.ndarray) -> float:
    """Logarithmic 2-norm mu(A) = lambda_max((A + A^T)/2).

    This is a diagnostic only (see optimal_diagonal_scaling below and docs/model.md): it is not
    used anywhere in adjoint.py or inverse.py, which solve on the original (A, B).
    """
    return float(np.linalg.eigvalsh(0.5 * (A + A.T)).max())


def optimal_diagonal_scaling(A: np.ndarray, bound: float = 4.0) -> tuple[np.ndarray, float]:
    """Find D = diag(d) minimising mu(D^-1 A D) (numerically, log-scale clipped to +-bound).

    Returns (d, mu). A state change x = D z gives the system z' = D^-1 A D z + D^-1 B u.
    """
    def f(logd: np.ndarray) -> float:
        logd = np.clip(logd, -bound, bound)
        return lognorm(np.diag(np.exp(-logd)) @ A @ np.diag(np.exp(logd)))

    res = minimize(f, np.zeros(A.shape[0]), method="Nelder-Mead",
                   options=dict(maxiter=4000, xatol=1e-8, fatol=1e-10))
    return np.exp(np.clip(res.x, -bound, bound)), float(res.fun)
