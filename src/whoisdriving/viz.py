"""Plotting helpers: road and car drawing, static lane-change paths, and the animated GIF."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # we only save figures to files, never plt.show() an interactive window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D

from .data import LANE_WIDTH

CAR_LENGTH, CAR_WIDTH = 4.5, 1.8


def draw_road(ax, x_max: float, equal_aspect: bool = True) -> None:
    """Three-lane road seen from above; target lane centred on e_y = 0, maneuvers start
    from the lane on the left (+3.5 m) or on the right (-3.5 m)."""
    lo, hi = -1.5 * LANE_WIDTH, 1.5 * LANE_WIDTH
    ax.axhspan(lo, hi, color="0.85", zorder=0)
    for y, style in ((lo, "-"), (-0.5 * LANE_WIDTH, (0, (6, 6))), (0.5 * LANE_WIDTH, (0, (6, 6))), (hi, "-")):
        ax.plot([0, x_max], [y, y], color="white", lw=2, ls=style, zorder=1)
    ax.set_xlim(0, x_max)
    ax.set_ylim(lo - 1, hi + 1)
    ax.set_aspect("equal" if equal_aspect else "auto")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("e_y [m]")


def car_patch(x: float, y: float, psi_deg: float, **kw) -> Rectangle:
    """Rectangle centred at (x, y) with heading psi (deg). Use the same axis scale on x and y."""
    rect = Rectangle((-CAR_LENGTH / 2, -CAR_WIDTH / 2), CAR_LENGTH, CAR_WIDTH, **kw)
    rect.set_transform(Affine2D().rotate_deg(psi_deg).translate(x, y))
    return rect


def plot_paths(trajs_by_driver: dict, vx: float, T: float, fname: str | None = None):
    """Static check: first maneuver of each driver, path in the (x, e_y) plane."""
    t = np.linspace(0, T, 501)
    fig, ax = plt.subplots(figsize=(10, 3))
    draw_road(ax, vx * T, equal_aspect=False)
    for name, trajs in trajs_by_driver.items():
        X = trajs[0].x(t)
        ax.plot(vx * t, X[:, 0], lw=2, label=name)
    ax.legend(loc="lower right")
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=150)
    return fig


OBSERVED_COLOR = "#2a78d6"  # categorical slot 1 (blue): observed / true
GHOST_COLOR = "#eb6834"     # categorical slot 2 (orange): ghost / identified


def animate_lane_changes(entries: list[dict], vx: float, fname: str, t_show: float = 9.0,
                          n_frames: int = 120, fps: int = 15,
                          window: tuple[float, float] = (10.0, 30.0)):
    """GIF with, for each driver, the observed car (solid) and a translucent 'ghost' car driven
    by the identified cost (same initial condition), camera following the cars.

    entries: one dict per driver, keys 'name', 'true_traj', 'ghost_traj' (Trajectory objects,
    same x0), 'true_theta', 'ident_theta' (arrays (q_psi, q_r, rho)) -- see scripts/animate.py.
    vx: longitudinal speed [m/s], same for every driver (constant in this model).
    window: (back, front) view distance [m] kept around the observed car's current position.

    The identified cost reproduces the observed path to within a millimetre (see
    scripts/replay.py): at true scale the two cars would visually overlap, which is itself the
    result worth showing, so each row also plots the e_y(t) gap in millimetres rather than
    relying on a visible gap between the cars.
    """
    t = np.linspace(0.0, t_show, n_frames)
    n = len(entries)
    fig, axes = plt.subplots(n, 2, figsize=(10, 2.6 * n), gridspec_kw=dict(width_ratios=[3, 1]))
    axes = np.atleast_2d(axes)

    rows = []
    for i, e in enumerate(entries):
        road_ax, gap_ax = axes[i, 0], axes[i, 1]
        draw_road(road_ax, vx * t_show, equal_aspect=True)
        road_ax.set_title(
            f"{e['name']}:  true (q_psi={e['true_theta'][0]:.2f}, q_r={e['true_theta'][1]:.2f}, "
            f"rho={e['true_theta'][2]:.2f})  vs  identified (q_psi={e['ident_theta'][0]:.2f}, "
            f"q_r={e['ident_theta'][1]:.2f}, rho={e['ident_theta'][2]:.2f})", fontsize=8.5)

        obs_patch = car_patch(0, 0, 0, facecolor=OBSERVED_COLOR, edgecolor="none", zorder=4)
        ghost_patch = car_patch(0, 0, 0, facecolor=GHOST_COLOR, alpha=0.4,
                                 edgecolor=GHOST_COLOR, ls="--", lw=1.5, zorder=5)
        road_ax.add_patch(obs_patch)
        road_ax.add_patch(ghost_patch)
        if i == 0:
            road_ax.legend([obs_patch, ghost_patch], ["observed", "ghost (identified cost)"],
                            loc="upper right", fontsize=7)

        X_true, X_ghost = e["true_traj"].x(t), e["ghost_traj"].x(t)
        gap_mm = (X_true[:, 0] - X_ghost[:, 0]) * 1000.0

        gap_ax.set_xlim(0, t_show)
        pad = max(1.0, np.abs(gap_mm).max() * 1.2)
        gap_ax.set_ylim(-pad, pad)
        gap_ax.axhline(0, color="0.85", lw=1, zorder=0)
        (gap_line,) = gap_ax.plot([], [], color=GHOST_COLOR, lw=1.5)
        gap_ax.set_xlabel("t [s]", fontsize=7)
        gap_ax.set_ylabel("e_y gap [mm]", fontsize=7)
        gap_ax.tick_params(labelsize=6)

        rows.append((road_ax, obs_patch, ghost_patch, X_true, X_ghost, gap_line, gap_mm))

    fig.tight_layout()

    def update(k):
        tk = t[k]
        xk = vx * tk
        artists = []
        for road_ax, obs_patch, ghost_patch, X_true, X_ghost, gap_line, gap_mm in rows:
            road_ax.set_xlim(xk - window[0], xk + window[1])
            obs_patch.set_transform(
                Affine2D().rotate_deg(X_true[k, 1]).translate(xk, X_true[k, 0]) + road_ax.transData)
            ghost_patch.set_transform(
                Affine2D().rotate_deg(X_ghost[k, 1]).translate(xk, X_ghost[k, 0]) + road_ax.transData)
            gap_line.set_data(t[: k + 1], gap_mm[: k + 1])
            artists += [obs_patch, ghost_patch, gap_line]
        return artists

    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim.save(fname, writer=PillowWriter(fps=fps))
    plt.close(fig)
