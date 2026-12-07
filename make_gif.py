"""Animated GIF of the cart-pole being stabilized by MPC (for the presentation).

Replays the closed loop of Experiment 1 from results/exp1_closed_loop.csv (no solver is
run).  All four solvers produce the same closed loop, so any of them can be chosen.
The plant is sampled every h = 0.1 s; frames in between are linearly interpolated for a
smooth animation (cosmetic only).

Geometry: pendulum length 1 (normalized model), bob at (q2 + sin q1, cos q1), so q1 > 0
tilts the pendulum to the right, as in Fig. 1 of the paper.

Output: results/cartpole_mpc.gif
"""
import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Wedge  # noqa: E402

from mpc_compare.plotting import BOUND, GRID, TEXT, TEXT_2, style  # noqa: E402
from mpc_compare.scenarios import CONFIG  # noqa: E402

CART_W, CART_H, WHEEL_R = 0.36, 0.18, 0.045
POLE_L = 1.0


def load(path, solver):
    t, X, U = [], [], []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["solver"] != solver:
                continue
            t.append(float(r["time_s"]))
            X.append([float(r[k]) for k in ("q1", "q2", "dq1", "dq2")])
            U.append(float(r["u"]))
    if not t:
        raise SystemExit(f"no rows for solver {solver!r} in {path}")
    return np.array(t), np.array(X), np.array(U)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="results/exp1_closed_loop.csv")
    ap.add_argument("--solver", default="SQP (handmade)")
    ap.add_argument("--out", default="results/cartpole_mpc.gif")
    ap.add_argument("--subframes", type=int, default=3, help="interpolated frames per sample")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds to hold first/last frame")
    ap.add_argument("--dpi", type=int, default=110)
    args = ap.parse_args()

    t, X, U = load(args.csv, args.solver)
    h = CONFIG.h
    fps = args.subframes / h

    # interpolated frames: state linear in time, input zero-order hold
    tf = np.linspace(t[0], t[-1], (len(t) - 1) * args.subframes + 1)
    Xf = np.column_stack([np.interp(tf, t, X[:, i]) for i in range(4)])
    Uf = U[np.minimum(np.searchsorted(t, tf, side="right") - 1, len(U) - 1)]
    n_hold = int(round(args.hold * fps))
    frames = [0] * n_hold + list(range(len(tf))) + [len(tf) - 1] * n_hold

    accent = style(args.solver)["color"]
    plt.rcParams.update({"font.size": 12, "text.color": TEXT})
    fig, ax = plt.subplots(figsize=(8, 4.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.85, bottom=0.03)
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-0.32, 1.38)
    ax.set_aspect("equal")
    ax.axis("off")

    # track and position bounds q2 in [q2_min, q2_max]
    ax.plot([-1.7, 1.7], [0, 0], color=TEXT_2, lw=2, zorder=1)
    for xb in (CONFIG.q2_min, CONFIG.q2_max):
        # the cart *center* is bounded, so draw the limit at the center position
        ax.plot([xb, xb], [-0.05, 0.62], color=BOUND, lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.text(xb, -0.16, f"$q_2 = {xb:+g}$ m", ha="center", va="top", color=TEXT_2,
                fontsize=10)
    ax.add_patch(Rectangle((-1.75, -0.08), 3.5, 0.08, color=GRID, zorder=0))

    # moving parts
    angle_zone = Wedge((0, 0), 0.75, 90 - np.degrees(CONFIG.q1_max), 90 + np.degrees(CONFIG.q1_max),
                       color=GRID, alpha=0.8, zorder=1, lw=0)
    ax.add_patch(angle_zone)
    upright, = ax.plot([], [], color=BOUND, lw=1, ls=":", zorder=2)
    cart = Rectangle((0, 0), CART_W, CART_H, facecolor="#f4f4f4", edgecolor=TEXT, lw=1.6, zorder=4)
    wheels = [Circle((0, 0), WHEEL_R, facecolor="white", edgecolor=TEXT, lw=1.4, zorder=5)
              for _ in range(2)]
    for p in (cart, *wheels):
        ax.add_patch(p)
    pole, = ax.plot([], [], color=TEXT, lw=4, solid_capstyle="round", zorder=6)
    bob = Circle((0, 0), 0.07, color=accent, zorder=7)
    ax.add_patch(bob)
    arrow = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", mutation_scale=18, lw=3,
                            color=accent, zorder=3)
    ax.add_patch(arrow)
    trail, = ax.plot([], [], color=accent, lw=1.2, alpha=0.35, zorder=2)

    fig.text(0.03, 0.955, "Nonlinear MPC stabilizing the cart-pole", ha="left", va="top",
             fontsize=14, fontweight="bold")
    info = fig.text(0.03, 0.885, "", ha="left", va="top", fontsize=11.5, family="monospace",
                    color=TEXT_2)
    ax.text(0.0, -0.16, rf"shaded: angle limit $|q_1| \leq {CONFIG.q1_max:g}$ rad", ha="center",
            va="top", color=TEXT_2, fontsize=10)

    pivot_y = WHEEL_R * 2 + CART_H
    trail_x, trail_y = [], []

    def draw(fi):
        i = frames[fi]
        q1, q2 = Xf[i, 0], Xf[i, 1]
        u = Uf[i]
        cart.set_xy((q2 - CART_W / 2, 2 * WHEEL_R))
        wheels[0].center = (q2 - CART_W / 3, WHEEL_R)
        wheels[1].center = (q2 + CART_W / 3, WHEEL_R)
        bx, by = q2 + POLE_L * np.sin(q1), pivot_y + POLE_L * np.cos(q1)
        pole.set_data([q2, bx], [pivot_y, by])
        bob.center = (bx, by)
        angle_zone.set_center((q2, pivot_y))
        upright.set_data([q2, q2], [pivot_y, pivot_y + POLE_L + 0.12])
        if fi == 0:
            trail_x.clear(); trail_y.clear()
        trail_x.append(bx); trail_y.append(by)
        trail.set_data(trail_x[-30:], trail_y[-30:])
        # input force arrow on the cart side it pushes from, length proportional to |u|
        L = 0.12 * abs(u)
        y_a = 2 * WHEEL_R + CART_H / 2
        if L > 1e-3:
            x_edge = q2 - CART_W / 2 if u > 0 else q2 + CART_W / 2
            arrow.set_positions((x_edge - np.sign(u) * L, y_a), (x_edge, y_a))
            arrow.set_visible(True)
        else:
            arrow.set_visible(False)
        info.set_text(f"t = {tf[i]:4.1f} s   u = {u:+5.2f} N   q1 = {q1:+5.2f} rad")
        return []

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    anim.save(args.out, writer=PillowWriter(fps=fps), dpi=args.dpi)
    print(f"wrote {args.out}  ({len(frames)} frames at {fps:g} fps, solver: {args.solver})")


if __name__ == "__main__":
    main()
