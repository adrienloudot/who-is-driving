"""End-to-end check: generate drivers, identify their cost, print a table.

Run:  python scripts/quickstart.py
"""
import numpy as np

from whoisdriving import (DRIVERS, bicycle_matrices, generate, identify, lognorm,
                          optimal_diagonal_scaling, relative_error, sample)
from whoisdriving.viz import plot_paths
from whoisdriving.data import T_HORIZON
from whoisdriving.model import VehicleParams

A, B = bicycle_matrices()
d, mu_opt = optimal_diagonal_scaling(A)
print(f"log-norm mu(A) = {lognorm(A):.2f} 1/s ; after optimal diagonal scaling: {mu_opt:.3f} 1/s")

print("Simulating drivers (fine solver)...")
data = generate(A, B, n_maneuvers=8)
plot_paths(data, VehicleParams().vx, T_HORIZON, "figures/paths.png")

for noise in (0.0, 1.0):
    print(f"\n=== noise scale {noise} ===")
    for h in (0.05, 0.01):
        for name, drv in DRIVERS.items():
            rng = np.random.default_rng(0)
            samples = [sample(tr, h, noise, rng) for tr in data[name]]
            line = f"h={h:.2f}  {name:9s} true {np.round(drv.theta, 3)}"
            for scheme in ("dG0", "cG1"):
                res = identify(A, B, samples, h, scheme)
                line += f" | {scheme} {np.round(res.theta, 3)} err {relative_error(res.theta, drv.theta):.3f}"
            print(line)
