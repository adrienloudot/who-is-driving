"""Ghost-car animation: for each driver, animate the observed lane change next to a
translucent 'ghost' car driven by the cost identified from noisy samples (same realistic
scenario as scripts/replay.py: h=0.05 / 20 Hz, sensor noise, cG1, 8 pooled maneuvers), with
both true and identified weights displayed.

Run: python scripts/animate.py
"""
import numpy as np

from whoisdriving import DRIVERS, bicycle_matrices, generate, identify, sample
from whoisdriving.data import T_HORIZON
from whoisdriving.lq import Driver, simulate
from whoisdriving.model import VehicleParams
from whoisdriving.viz import animate_lane_changes

A, B = bicycle_matrices()
vx = VehicleParams().vx
data = generate(A, B, n_maneuvers=8)

H, NOISE = 0.05, 1.0  # 20 Hz, realistic sensor noise

entries = []
for name, drv in DRIVERS.items():
    trajs = data[name]
    rng = np.random.default_rng(0)
    samples = [sample(tr, H, NOISE, rng) for tr in trajs]
    res = identify(A, B, samples, H, "cG1")
    ghost_driver = Driver(f"{name}-ghost", res.q(), res.theta[2])

    true_traj = trajs[0]
    x0 = true_traj.x(0.0)[0]
    ghost_traj = simulate(A, B, ghost_driver, x0, T_HORIZON)

    entries.append(dict(name=name, true_traj=true_traj, ghost_traj=ghost_traj,
                         true_theta=drv.theta, ident_theta=res.theta))
    print(f"{name:9s} true {np.round(drv.theta, 3)}  identified {np.round(res.theta, 3)}")

animate_lane_changes(entries, vx, "figures/lane_changes.gif", t_show=9.0)
print("Saved figures/lane_changes.gif")
