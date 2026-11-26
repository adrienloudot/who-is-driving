"""Fingerprint: identified cost weights vs true weights, with error bars,
at two sampling rates (20 Hz and 100 Hz).

For each driver, identifies theta = (q_psi, q_r, rho) from N_TRIALS independent noisy
samplings (cG1 scheme, pooling N_MANEUVERS maneuvers), at h=0.05 (20 Hz) and h=0.01 (100 Hz).
The three parameters live on very different scales (q_psi ~ 0.05-0.5, q_r ~ 0.1-3,
rho ~ 0.15-4), so each gets its own 0-based subplot rather than one shared axis.

Saves figures/fingerprint.csv and figures/fingerprint.png.
Run: python scripts/fingerprint.py
"""
import csv

import matplotlib

matplotlib.use("Agg")  # we only save the figure, never plt.show() an interactive window
import matplotlib.pyplot as plt
import numpy as np

from whoisdriving import DRIVERS, bicycle_matrices, generate, identify, sample

A, B = bicycle_matrices()
N_MANEUVERS = 4
N_TRIALS = 30
RATES = [("20 Hz", 0.05), ("100 Hz", 0.01)]
PARAM_NAMES = ("q_psi", "q_r", "rho")
COLORS = {"20 Hz": "#2a78d6", "100 Hz": "#eb6834"}   # categorical slots 1-2, see dataviz palette

data = generate(A, B, n_maneuvers=N_MANEUVERS)
rows = []
results = {}  # (driver, rate label) -> (mean[3], std[3])
for name, drv in DRIVERS.items():
    trajs = data[name]
    for label, h in RATES:
        thetas = []
        for trial in range(N_TRIALS):
            rng = np.random.default_rng(2000 + trial)
            samples = [sample(tr, h, noise_scale=1.0, rng=rng) for tr in trajs]
            thetas.append(identify(A, B, samples, h, "cG1").theta)
        thetas = np.array(thetas)
        mean, std = thetas.mean(axis=0), thetas.std(axis=0)
        results[(name, label)] = (mean, std)
        for p, pname in enumerate(PARAM_NAMES):
            rows.append(dict(driver=name, rate=label, param=pname,
                              true=drv.theta[p], mean=mean[p], std=std[p]))
        print(f"{name:9s} {label:7s} theta_hat = {np.round(mean, 3)} +- {np.round(std, 3)} "
              f"(true {np.round(drv.theta, 3)})")

with open("figures/fingerprint.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["driver", "rate", "param", "true", "mean", "std"])
    w.writeheader()
    w.writerows(rows)

drivers = list(DRIVERS.keys())
x = np.arange(len(drivers))
width = 0.32

fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
for ax, pname in zip(axes, PARAM_NAMES):
    p = PARAM_NAMES.index(pname)
    for i, (label, h) in enumerate(RATES):
        means = [results[(d, label)][0][p] for d in drivers]
        stds = [results[(d, label)][1][p] for d in drivers]
        offset = (i - 0.5) * width
        ax.bar(x + offset, means, width, yerr=stds, capsize=3, color=COLORS[label],
               label=label if ax is axes[0] else None)
    true_vals = [DRIVERS[d].theta[p] for d in drivers]
    ax.scatter(x, true_vals, marker="D", s=45, color="#0b0b0b", zorder=5,
               label="true" if ax is axes[0] else None)
    ax.set_xticks(x)
    ax.set_xticklabels(drivers)
    ax.set_title(pname)
    ax.set_ylim(bottom=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_ylabel("cost weight")
fig.suptitle("Identified cost weights vs true weights (mean +- std, 30 noisy draws)")
fig.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.96), frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.90))
fig.savefig("figures/fingerprint.png", dpi=150)
print("\nSaved figures/fingerprint.csv and figures/fingerprint.png")
