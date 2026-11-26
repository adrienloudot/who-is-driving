"""Forward problem: finite-horizon LQ regulator (F = 0) and closed-loop simulation.

    J = int_0^T ( x^T Q x + rho u^T u ) dt,   Q = diag(q),   no terminal cost.
    -P' = A^T P + P A - P B B^T P / rho + Q,   P(T) = 0,   u = -B^T P x / rho.

Data are generated with a fine adaptive solver (rtol ~ 1e-11) so that the errors measured
later come from the inverse scheme, not from the data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

RTOL, ATOL = 1e-11, 1e-13


@dataclass(frozen=True)
class Driver:
    name: str
    q: np.ndarray   # diagonal of Q, (q_y, q_psi, q_vy, q_r); convention q_y = 1, q_vy = 0
    rho: float      # steering-effort weight

    @property
    def theta(self) -> np.ndarray:
        """Identified parameters theta = (q_psi, q_r, rho)."""
        return np.array([self.q[1], self.q[3], self.rho])


@dataclass
class Trajectory:
    """Exact closed-loop trajectory; x(t) and u(t) accept scalar or array t."""
    _xsol: object
    _Psol: object
    B: np.ndarray
    rho: float
    T: float

    def x(self, t) -> np.ndarray:
        """States, shape (len(t), 4)."""
        return np.atleast_2d(self._xsol(np.atleast_1d(t)).T)

    def u(self, t) -> np.ndarray:
        """Steering angle [deg], shape (len(t),)."""
        t = np.atleast_1d(t)
        n = self.B.size
        P = self._Psol(t).reshape(n, n, -1)
        return -np.einsum("i,ijk,jk->k", self.B, P, self._xsol(t)) / self.rho


def solve_riccati(A: np.ndarray, B: np.ndarray, Q: np.ndarray, rho: float, T: float):
    """Backward integration of the differential Riccati equation; returns dense output P(t)."""
    n = A.shape[0]

    def rhs(t, Pv):
        P = Pv.reshape(n, n)
        PB = P @ B
        return -(A.T @ P + P @ A - np.outer(PB, PB) / rho + Q).ravel()

    sol = solve_ivp(rhs, [T, 0.0], np.zeros(n * n), dense_output=True, rtol=RTOL, atol=ATOL)
    return sol.sol


def simulate(A: np.ndarray, B: np.ndarray, driver: Driver, x0: np.ndarray, T: float) -> Trajectory:
    Psol = solve_riccati(A, B, np.diag(driver.q), driver.rho, T)
    n = A.shape[0]

    def rhs(t, x):
        P = Psol(t).reshape(n, n)
        return A @ x - B * (B @ P @ x) / driver.rho

    sol = solve_ivp(rhs, [0.0, T], x0, dense_output=True, rtol=RTOL, atol=ATOL)
    return Trajectory(sol.sol, Psol, B, driver.rho, T)
