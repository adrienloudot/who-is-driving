"""Manufactured solution: observed orders of the adjoint schemes must be ~1 (dG0) and ~2 (cG1)."""
import numpy as np
import pytest

from whoisdriving import bicycle_matrices, solve_adjoint

A, _ = bicycle_matrices()
T = 2.0


def p_exact(t):
    return np.column_stack([np.sin(2 * t), np.cos(t), t**2 / 4, np.exp(-t)])


def dp_exact(t):
    return np.column_stack([2 * np.cos(2 * t), -np.sin(t), t / 2, -np.exp(-t)])


def error(h, scheme):
    t = np.linspace(0, T, int(round(T / h)) + 1)
    g = -dp_exact(t) - p_exact(t) @ A          # g = -p' - A^T p (row-wise)
    p = solve_adjoint(A, g, h, scheme, pT=p_exact(t)[-1])
    return np.abs(p - p_exact(t)).max()


@pytest.mark.parametrize("scheme,order", [("dG0", 1), ("cG1", 2)])
def test_order(scheme, order):
    e1, e2 = error(0.01, scheme), error(0.005, scheme)
    observed = np.log2(e1 / e2)
    assert abs(observed - order) < 0.15, observed
