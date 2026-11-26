"""Finite element schemes in time for the adjoint (costate) equation

    -p'(t) = A^T p(t) + g(t)  on (0, T),     p(T) = p_T.

Schemes on the uniform grid t_k = k h (nodal values p_k):
  dG0 : discontinuous P0, upwind = implicit Euler, order 1
        (I - h A^T) p_k = p_{k+1} + h g_k
  cG1 : continuous P1 trial, P0 test (trapezoidal source) = Crank-Nicolson, order 2
        (I - h/2 A^T) p_k = (I + h/2 A^T) p_{k+1} + h/2 (g_k + g_{k+1})
"""
from __future__ import annotations

import numpy as np

SCHEMES = ("dG0", "cG1")


def solve_adjoint(A: np.ndarray, g: np.ndarray, h: float, scheme: str = "cG1",
                  pT: np.ndarray | None = None) -> np.ndarray:
    """g: source at the nodes, shape (N+1, n). Returns p at the nodes, shape (N+1, n)."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    N, n = g.shape[0] - 1, g.shape[1]
    p = np.zeros_like(g, dtype=float)
    if pT is not None:
        p[N] = pT
    I = np.eye(n)
    if scheme == "dG0":
        L = np.linalg.inv(I - h * A.T)
        for k in range(N - 1, -1, -1):
            p[k] = L @ (p[k + 1] + h * g[k])
    else:
        L = np.linalg.inv(I - 0.5 * h * A.T)
        R = I + 0.5 * h * A.T
        for k in range(N - 1, -1, -1):
            p[k] = L @ (R @ p[k + 1] + 0.5 * h * (g[k] + g[k + 1]))
    return p
