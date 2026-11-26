"""Inverse problem: recover theta = (q_psi, q_r, rho) from sampled trajectories.

Pontryagin (F = 0):  -p' = A^T p + Q x,  p(T) = 0,  rho u + B^T p = 0.
p is linear in Q:    p = p_y + q_psi p_psi + q_r p_r,  with  -p_i' = A^T p_i + x_i e_i,  p_i(T) = 0.
Hence at every sample t_k:

    q_psi B^T p_psi(t_k) + q_r B^T p_r(t_k) + rho u_k = - B^T p_y(t_k)

stacked over all samples and maneuvers, solved by non-negative least squares (3 unknowns).

Design choices (each checked numerically):
  * scale fixed by q_y = 1, NOT by rho = 1 (the latter is ~30x worse conditioned);
  * no weight on v_y (nearly collinear with q_r);
  * no terminal cost (a noisy x(T) multiplied by F ruins the regression).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from .adjoint import solve_adjoint

I_Y, I_PSI, I_R = 0, 1, 3


@dataclass
class Identification:
    theta: np.ndarray        # (q_psi, q_r, rho)
    cond: float              # condition number of the column-normalised regressor matrix
    residual: float          # relative residual of the least-squares fit

    def q(self) -> np.ndarray:
        """Full diagonal of Q with the conventions q_y = 1, q_vy = 0."""
        return np.array([1.0, self.theta[0], 0.0, self.theta[1]])


def _adjoint_column(A, B, X, i, h, scheme):
    g = np.zeros_like(X)
    g[:, i] = X[:, i]
    return solve_adjoint(A, g, h, scheme) @ B


def regression_block(A, B, X, U, h, scheme="cG1"):
    """Regressor block (N+1, 3) and right-hand side (N+1,) for one maneuver."""
    cols = [_adjoint_column(A, B, X, i, h, scheme) for i in (I_PSI, I_R)]
    Phi = np.column_stack(cols + [U])
    rhs = -_adjoint_column(A, B, X, I_Y, h, scheme)
    return Phi, rhs


def identify(A, B, samples, h, scheme="cG1") -> Identification:
    """samples: list of (t, X, U) on the same uniform grid of step h."""
    blocks = [regression_block(A, B, X, U, h, scheme) for (_, X, U) in samples]
    Phi = np.vstack([b[0] for b in blocks])
    rhs = np.concatenate([b[1] for b in blocks])
    theta, res = nnls(Phi, rhs)
    cond = np.linalg.cond(Phi / np.linalg.norm(Phi, axis=0))
    return Identification(theta, float(cond), float(res / np.linalg.norm(rhs)))


def relative_error(theta_hat: np.ndarray, theta_true: np.ndarray) -> float:
    return float(np.linalg.norm(theta_hat - theta_true) / np.linalg.norm(theta_true))
