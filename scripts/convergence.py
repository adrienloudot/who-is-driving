"""Convergence study: identification error vs timestep h, for dG0 and cG1.

Expected orders (see adjoint.py docstring): dG0 (upwind / implicit Euler) is O(h), cG1
(Crank-Nicolson) is O(h^2). Checked first noiseless -- pure discretization error, averaged
over the 3 drivers -- then with sensor noise (30 draws per h, 'normal' driver) to see where
the noise floor takes over from the discretization error (errors-in-variables bias on rho,
see the Limitations section of the README).

Saves figures/convergence.csv (one row per (h, scheme, noise, driver, trial)) and
figures/convergence_h.png.

Run: python scripts/convergence.py
"""
import csv

import matplotlib

matplotlib.use("Agg")  # we only save the figure, never plt.show() an interactive window
import matplotlib.pyplot as plt
import numpy as np

from whoisdriving import DRIVERS, bicycle_matrices, generate, identify, relative_error, sample
from whoisdriving.adjoint import SCHEMES

A, B = bicycle_matrices()
H_VALUES = np.array([0.2, 0.1, 0.05, 0.025, 0.0125])   # geometric, all divide T = 10 s
N_MANEUVERS = 3
N_TRIALS = 30
NOISE_DRIVER = "normal"

data = generate(A, B, n_maneuvers=N_MANEUVERS)
rows = []

# --- noiseless: pure discretization error, averaged over the 3 drivers ---
noiseless = {s: [] for s in SCHEMES}
for h in H_VALUES:
    for scheme in SCHEMES:
        errs = []
        for name, drv in DRIVERS.items():
            samples = [sample(tr, h) for tr in data[name]]
            e = relative_error(identify(A, B, samples, h, scheme).theta, drv.theta)
            errs.append(e)
            rows.append(dict(h=h, scheme=scheme, noise=0.0, driver=name, trial=0, error=e))
        noiseless[scheme].append(float(np.mean(errs)))

# --- with sensor noise: 30 draws per (h, scheme), 'normal' driver only ---
drv, trajs = DRIVERS[NOISE_DRIVER], data[NOISE_DRIVER]
noisy_mean = {s: [] for s in SCHEMES}
noisy_std = {s: [] for s in SCHEMES}
for h in H_VALUES:
    for scheme in SCHEMES:
        errs = []
        for trial in range(N_TRIALS):
            rng = np.random.default_rng(1000 + trial)
            samples = [sample(tr, h, noise_scale=1.0, rng=rng) for tr in trajs]
            e = relative_error(identify(A, B, samples, h, scheme).theta, drv.theta)
            errs.append(e)
            rows.append(dict(h=h, scheme=scheme, noise=1.0, driver=NOISE_DRIVER, trial=trial, error=e))
        noisy_mean[scheme].append(float(np.mean(errs)))
        noisy_std[scheme].append(float(np.std(errs)))

with open("figures/convergence.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["h", "scheme", "noise", "driver", "trial", "error"])
    w.writeheader()
    w.writerows(rows)

print("Observed convergence orders (noiseless):")
for scheme in SCHEMES:
    slope_all, _ = np.polyfit(np.log(H_VALUES), np.log(noiseless[scheme]), 1)
    # asymptotic order from the two finest h (h -> 0 regime, away from the pre-asymptotic
    # behaviour at the coarsest h where the Taylor expansion behind the order is not yet valid)
    slope_fine = np.log2(noiseless[scheme][-2] / noiseless[scheme][-1])
    expect = "1" if scheme == "dG0" else "2"
    print(f"  {scheme}: slope over full range = {slope_all:.2f} | "
          f"asymptotic (finest 2 points) = {slope_fine:.2f}  (expect {expect})")

print("\nWith noise (mean +- std over 30 draws, 'normal' driver):")
for i, h in enumerate(H_VALUES):
    line = f"  h={h:.4f} "
    for scheme in SCHEMES:
        line += f"| {scheme} {noisy_mean[scheme][i]:.3f} +- {noisy_std[scheme][i]:.3f} "
    print(line)

fig, ax = plt.subplots(figsize=(6, 5))
colors = {"dG0": "C0", "cG1": "C1"}
for scheme in SCHEMES:
    ax.loglog(H_VALUES, noiseless[scheme], "o-", color=colors[scheme], label=f"{scheme}, no noise")
    ax.errorbar(H_VALUES, noisy_mean[scheme], yerr=noisy_std[scheme], fmt="s--",
                color=colors[scheme], alpha=0.6, capsize=3,
                label=f"{scheme}, noise ({N_TRIALS} draws)")
# reference slopes, anchored to pass through each scheme's noiseless point at the coarsest h
ax.loglog(H_VALUES, noiseless["dG0"][0] * (H_VALUES / H_VALUES[0]) ** 1, ":", color="0.4",
          label="slope 1 (ref.)")
ax.loglog(H_VALUES, noiseless["cG1"][0] * (H_VALUES / H_VALUES[0]) ** 2, "-.", color="0.4",
          label="slope 2 (ref.)")
ax.set_xlabel("h [s]")
ax.set_ylabel("relative error on theta")
ax.set_title("Identification error vs timestep")
ax.legend(fontsize=8)
ax.invert_xaxis()
fig.tight_layout()
fig.savefig("figures/convergence_h.png", dpi=150)
print("\nSaved figures/convergence.csv and figures/convergence_h.png")
