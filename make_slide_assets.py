"""Figures and diagrams for the presentation, sized for a 10 x 5.625 in slide.

Reads the experiment CSVs in results/ and writes PNGs (transparent background) to
slides_assets/.  The problem-size figure is made only once results/exp4_horizon.csv exists
(run exp4_horizon.py first); everything else is available now.

    .\\venv\\Scripts\\python.exe make_slide_assets.py
"""
import csv
import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from mpc_compare.plotting import SOLVER_ORDER, SOLVER_STYLE  # noqa: E402

OUT = "slides_assets"
TEXT, TEXT_2, GRID, BOUND = "#1a1a1a", "#5f5f5f", "#e3e3e3", "#9c9c9c"
IP_COLOR, SQP_COLOR = "#257de0", "#f47230"     # family colors in the diagrams
LABEL = {"IPOPT": "IPOPT", "IPM (handmade)": "IPM (ours)", "OpenSQP": "OpenSQP",
         "SQP (handmade)": "SQP (ours)"}


def setup():
    plt.rcParams.update({
        "font.family": "Arial",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
        "font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
        "legend.fontsize": 12.5, "lines.linewidth": 2.2, "lines.markersize": 7,
        "axes.edgecolor": BOUND, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
        "ytick.color": TEXT_2, "text.color": TEXT, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.dpi": 250, "savefig.bbox": "tight",
        "savefig.transparent": True, "savefig.pad_inches": 0.06,
    })


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


SLIDE_SOLVERS = ["IPOPT", "OpenSQP"]   # the two solvers the talk compares
FIG_SIZE = (6.0, 3.8)                   # every results figure has this size


def line_kw(name, **extra):
    st = SOLVER_STYLE[name]
    return dict(color=st["color"], ls="-", marker=st["marker"], label=LABEL[name], **extra)


def end_label(ax, x, y, name, dx=0.25):
    ax.annotate(LABEL[name], (x, y), xytext=(x + dx, y), color=TEXT, fontsize=12.5,
                va="center", ha="left", annotation_clip=False)


def top_legend(ax, ncol=2):
    ax.legend(ncol=ncol, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=2.4,
              columnspacing=1.4, fontsize=12.5)


# ---------------------------------------------------------------------------------------
# Results figures
# ---------------------------------------------------------------------------------------
def fig_warm_start():
    rows = list(csv.DictReader(open("results/exp2_warm_start.csv")))
    levels = ["0.0", "0.001", "0.003", "0.01", "0.03", "0.1", "0.3", "1.0"]
    ticks = ["0", ".001", ".003", ".01", ".03", ".1", ".3", "1"]
    q = {(n, lev): np.percentile([float(r["iters"]) for r in rows if r["solver"] == n and r["sigma"] == lev],
                                 [25, 50, 75])
         for n in SLIDE_SOLVERS for lev in levels + ["cold"]}
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    xs = np.arange(len(levels))
    xc = len(levels) + 0.8          # cold start, set apart from the warm-start axis
    for name in SLIDE_SOLVERS:
        st = SOLVER_STYLE[name]
        band = np.array([q[(name, lev)] for lev in levels])
        ax.plot(xs, band[:, 1], **line_kw(name))
        ax.fill_between(xs, band[:, 0], band[:, 2], color=st["color"], alpha=0.18, lw=0)
        lo, mid, hi = q[(name, "cold")]
        dx = -0.15 if name == SLIDE_SOLVERS[0] else 0.15     # keep the two cold points apart
        ax.errorbar([xc + dx], [mid], yerr=[[mid - lo], [hi - mid]], color=st["color"], marker=st["marker"],
                    ls="none", capsize=4, lw=2)
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_ylim(1.6, 110)
    ax.set_xticks(list(xs) + [xc])
    ax.set_xticklabels(ticks + ["cold"])
    ax.axvline(xc - 0.45, color=GRID, lw=1.2)
    ax.set_xlim(-0.4, xc + 0.4)
    ax.set_xlabel(r"noise added to the warm start, $\sigma$")
    ax.set_ylabel("iterations to converge")
    top_legend(ax)
    save(fig, "fig_warm_start.png")


def fig_budget(path="results/exp8_early_termination_s1.csv", cost_thr=None, name="fig_budget.png"):
    """Exp. 8: failed runs out of 50 vs. iterations allowed.  A run fails if it violates a
    constraint, or (cost_thr given) if its closed-loop cost exceeds (1 + cost_thr) x exact MPC."""
    if not os.path.exists(path):
        print(f"skipped fig_budget.png: {path} missing (run exp8_early_termination.py)")
        return
    rows = list(csv.DictReader(open(path)))
    budgets = sorted({int(r["budget"]) for r in rows})
    n_runs = len({r["ic"] for r in rows})
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for solver in SLIDE_SOLVERS:
        failed = lambda r: int(r["failed"]) or (cost_thr is not None and  # noqa: E731
                                                float(r["cost"]) > (1 + cost_thr) * float(r["exact_cost"]))
        nf = [sum(failed(r) for r in rows if r["solver"] == solver and int(r["budget"]) == k)
              for k in budgets]
        ax.plot(budgets, nf, **line_kw(solver), clip_on=False, zorder=3)
    ax.set_xticks(budgets)
    ax.set_ylim(0, n_runs)
    ax.set_xlabel("iterations allowed")
    ax.set_ylabel("failed runs (#)")
    top_legend(ax)
    save(fig, name)


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion k/n."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def fig_disturbance(path="results/exp9_disturbance.csv"):
    """Exp. 9: failed runs (constraint violation) out of 40 under velocity kicks vs. budget."""
    if not os.path.exists(path):
        print("skipped fig_disturbance.png: run exp9_disturbance.py first")
        return
    rows = list(csv.DictReader(open(path)))
    budgets = sorted({int(r["budget"]) for r in rows})          # last one is the exact MPC
    ks, exact = budgets[:-1], budgets[-1]
    n_runs = len({(r["w"], r["ic"]) for r in rows})
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    xc = ks[-1] + 1.5
    for solver in SLIDE_SOLVERS:
        nf = {k: sum(int(r["failed"]) for r in rows if r["solver"] == solver and int(r["budget"]) == k)
              for k in budgets}
        st = SOLVER_STYLE[solver]
        ci = np.array([wilson(nf[k], n_runs) for k in budgets]) * n_runs
        ax.plot(ks, [nf[k] for k in ks], **line_kw(solver), clip_on=False, zorder=3)
        ax.fill_between(ks, ci[:-1, 0], ci[:-1, 1], color=st["color"], alpha=0.18, lw=0)
        dx = -0.2 if solver == SLIDE_SOLVERS[0] else 0.2      # keep the two exact points apart
        ax.errorbar([xc + dx], [nf[exact]], yerr=[[nf[exact] - ci[-1, 0]], [ci[-1, 1] - nf[exact]]],
                    color=st["color"], marker=st["marker"], ls="none", capsize=4, lw=2, clip_on=False,
                    zorder=3)
    ax.axvline(xc - 0.75, color=GRID, lw=1.2)
    ax.set_xticks(ks + [xc])
    ax.set_xticklabels([str(k) for k in ks] + ["exact"])
    ax.set_xlim(0.5, xc + 0.5)
    ax.set_ylim(0, n_runs)
    ax.set_xlabel("iterations allowed")
    ax.set_ylabel("failed runs (#)")
    top_legend(ax)
    save(fig, "fig_disturbance.png")


def fig_horizon():
    path = "results/exp4_horizon.csv"
    if not os.path.exists(path):
        print("skipped fig_horizon.png: run exp4_horizon.py first")
        return
    rows = list(csv.DictReader(open(path)))
    horizons = sorted({int(r["N"]) for r in rows})
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    for name in SLIDE_SOLVERS:
        q = np.array([np.nanpercentile([float(r["time"]) * 1e3 for r in rows if r["solver"] == name
                                        and int(r["N"]) == N and r["start"] == "warm"], [25, 50, 75])
                      for N in horizons])
        ax.plot(horizons, q[:, 1], **line_kw(name))
        ax.fill_between(horizons, q[:, 0], q[:, 2], color=SOLVER_STYLE[name]["color"], alpha=0.18, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(horizons)
    ax.set_xticklabels([str(N) for N in horizons])
    ax.minorticks_off()
    ax.axhline(100, color=TEXT_2, lw=1.2)
    ax.text(horizons[0], 120, "sampling period (100 ms)", fontsize=12.5, color=TEXT_2, va="bottom")
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.set_ylim(1, 3000)
    ax.set_xlabel(r"horizon $N$")
    ax.set_ylabel("wall time per solve [ms]")
    top_legend(ax)
    save(fig, "fig_horizon.png")


def fig_constraints():
    """Exp. 7: iterations and wall time per QP vs. active constraints, IP vs active-set solvers."""
    path = "results/exp7_qp_wall_time.csv"
    if not os.path.exists(path):
        print("skipped fig_constraints.png: run exp7_qp_wall_time.py first")
        return
    rows = [r for r in csv.DictReader(open(path)) if r["ok"] == "1" and float(r["err"]) < 1e-4]
    m_eq = 80        # quadprog's iteration count includes adding the 80 dynamics constraints
    bins = [(0, 0), (1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
    xs = [0.5 * (lo + hi) for lo, hi in bins]
    style = {"PIQP": dict(color="#00b894", marker="^", ls="-"),
             "Clarabel": dict(color="#257de0", marker="o", ls="-"),
             "DAQP": dict(color="#f2a600", marker="D", ls="--"),
             "quadprog": dict(color="#f47230", marker="s", ls="--")}
    fam = {"PIQP": "interior point", "Clarabel": "interior point",
           "DAQP": "active set", "quadprog": "active set"}

    def med(name, key, lo, hi):
        v = [float(r[key]) - (m_eq if key == "iters" and name == "quadprog" else 0)
             for r in rows if r["solver"] == name and lo <= int(r["n_active"]) <= hi]
        return np.median(v)

    fig, (ax_i, ax_t) = plt.subplots(1, 2, figsize=(8.8, 3.3), gridspec_kw=dict(wspace=0.32))
    for name in style:
        it = [med(name, "iters", lo, hi) for lo, hi in bins]
        tm = [med(name, "time_us", lo, hi) for lo, hi in bins]
        ax_i.plot(xs, it, label=f"{name} ({fam[name]})", **style[name])
        ax_t.plot(xs, tm, **style[name])
    ax_i.set_ylim(0, 26)
    ax_i.set_ylabel("iterations per QP")
    ax_t.set_yscale("log")
    ax_t.set_ylim(100, 2000)
    ax_t.set_yticks([100, 200, 500, 1000, 2000])
    ax_t.set_yticklabels(["100", "200", "500", "1000", "2000"])
    ax_t.minorticks_off()
    ax_t.set_ylabel(r"wall time per QP [$\mu$s]")
    for ax, title in ((ax_i, "Iterations"), (ax_t, "Wall time")):
        ax.set_xlabel("active constraints at the solution")
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
    ax_i.text(19, 8.6, "PIQP and Clarabel\n(same counts)", ha="right", va="top", fontsize=11.5,
              color=TEXT)
    ax_t.text(19, 165, "PIQP and DAQP", ha="right", va="top", fontsize=11.5, color=TEXT)
    ax_i.legend(ncol=4, loc="lower left", bbox_to_anchor=(-0.02, 1.12), handlelength=2.2,
                columnspacing=1.0, fontsize=11)
    save(fig, "fig_constraints.png")


# ---------------------------------------------------------------------------------------
# Diagrams
# ---------------------------------------------------------------------------------------
def _toy():
    """min f(x) over the box 0 <= x <= 1: a curved valley x2 = a + b x1^2 that descends
    towards x1 > 1, so the solution z* = (1, a + b) has the bound x1 <= 1 active."""
    a, b, k = 0.25, 0.55, 4.0

    def f(x):
        return -1.5 * x[0] + 0.3 * x[0] ** 2 + k * (x[1] - a - b * x[0] ** 2) ** 2

    def grad(x):
        r = x[1] - a - b * x[0] ** 2
        return np.array([-1.5 + 0.6 * x[0] - 4 * k * b * x[0] * r, 2 * k * r])

    def hess(x):
        r = x[1] - a - b * x[0] ** 2
        h12 = -4 * k * b * x[0]
        H = np.array([[0.6 + 2 * k * ((2 * b * x[0]) ** 2 - 2 * b * r), h12], [h12, 2 * k]])
        w, V = np.linalg.eigh(H)                      # damp to positive definite
        return V @ np.diag(np.maximum(w, 1e-2)) @ V.T

    return f, grad, hess


def diagram_two_methods():
    f, grad, hess = _toy()
    x0 = np.array([0.15, 0.55])

    # central path: minimizers of the barrier problem for decreasing mu
    def barrier_min(mu, start):
        fb = lambda x: f(x) - mu * np.sum(np.log(x) + np.log(1 - x))  # noqa: E731
        r = minimize(fb, start, method="Nelder-Mead",
                     bounds=[(1e-9, 1 - 1e-9)] * 2, options=dict(xatol=1e-10, fatol=1e-12, maxiter=4000))
        return r.x
    mus = np.logspace(0.3, -4, 60)
    path, p = [], np.array([0.5, 0.5])
    for mu in mus:
        p = barrier_min(mu, p)
        path.append(p)
    path = np.array(path)
    dots_mu = [1.0, 0.2, 0.04, 0.008, 0.0016]
    dots = []
    p = np.array([0.5, 0.5])
    for mu in dots_mu:
        p = barrier_min(mu, p)
        dots.append(p)
    dots = np.array(dots)

    # SQP with the exact Hessian on the box: each QP solved exactly (tiny, use SLSQP)
    sqp = [x0]
    x = x0.copy()
    for _ in range(6):
        g, H = grad(x), hess(x)
        q = minimize(lambda p: g @ p + 0.5 * p @ H @ p, np.zeros(2), jac=lambda p: g + H @ p,
                     bounds=[(-x[0], 1 - x[0]), (-x[1], 1 - x[1])], method="SLSQP",
                     options=dict(ftol=1e-14))
        x = x + q.x
        sqp.append(x.copy())
        if np.linalg.norm(q.x) < 1e-8:
            break
    sqp = np.array(sqp)
    # drop repeated final points
    keep = [0] + [i for i in range(1, len(sqp)) if np.linalg.norm(sqp[i] - sqp[i - 1]) > 1e-4]
    sqp = sqp[keep]
    xstar = path[-1]

    gx, gy = np.meshgrid(np.linspace(-0.12, 1.22, 300), np.linspace(-0.15, 1.12, 300))
    F = np.vectorize(lambda a, b: f(np.array([a, b])))(gx, gy)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.9), gridspec_kw=dict(wspace=0.08))
    for ax, title in zip(axes, ("Interior point", "SQP")):
        inside = F[(gx >= 0) & (gx <= 1) & (gy >= 0) & (gy <= 1)]
        ax.contour(gx, gy, F, levels=np.quantile(inside, np.linspace(0.03, 0.75, 9)), colors="#d5d5d5",
                   linewidths=1.0, linestyles="solid", zorder=2)
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="#f2f2f2", edgecolor="none", zorder=1))
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=BOUND, lw=1.6, zorder=2))
        ax.plot(*x0, "o", color=TEXT, ms=8, zorder=5)
        ax.annotate("start", x0, xytext=(x0[0] - 0.02, x0[1] - 0.12), fontsize=13, color=TEXT_2)
        ax.plot(*xstar, marker="*", color=TEXT, ms=17, zorder=6)
        ax.annotate(r"$z^\star$", xstar, xytext=(xstar[0] + 0.05, xstar[1] + 0.05), fontsize=15)
        ax.set_xlim(-0.12, 1.22)
        ax.set_ylim(-0.15, 1.12)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=16, fontweight="bold", loc="left", x=0.04)
    ax = axes[0]
    ax.plot(path[:, 0], path[:, 1], color=IP_COLOR, lw=2.4, zorder=3)
    ax.plot(dots[:, 0], dots[:, 1], "o", color=IP_COLOR, ms=7, zorder=4)
    ax.annotate("", xy=path[0], xytext=x0, zorder=3,
                arrowprops=dict(arrowstyle="-|>", color=IP_COLOR, lw=2, shrinkA=5, shrinkB=4))
    ax.text(0.62, 0.2, "central path\n" r"as $\mu \to 0$", fontsize=13, color=TEXT, ha="center")
    ax = axes[1]
    for a, b in zip(sqp[:-1], sqp[1:]):
        ax.annotate("", xy=b, xytext=a, zorder=3,
                    arrowprops=dict(arrowstyle="-|>", color=SQP_COLOR, lw=2.2, shrinkA=4, shrinkB=4))
    ax.plot(sqp[1:, 0], sqp[1:, 1], "o", color=SQP_COLOR, ms=7, zorder=4)
    ax.text(0.93, 0.2, "steps land on\nthe bound", fontsize=13, color=TEXT, ha="right")
    save(fig, "diagram_two_methods.png")
    print("   SQP iterates:", np.round(sqp, 3).tolist(), " z* =", np.round(xstar, 4))


def diagram_active_set():
    """Parametric view of Theorem 1: z*(theta) = projection of theta onto a hexagon.
    Outside the hexagon, the theta-plane splits into regions with a constant optimal active set
    (one per edge, bounded by the edge normals at its two corners, and one per corner).  A small
    change in theta stays in the same region, so the solution keeps the same active set."""
    ang = np.radians(30 + 60 * np.arange(6))
    V = np.column_stack([np.cos(ang), np.sin(ang)])                 # corners
    E = [(V[i], V[(i + 1) % 6]) for i in range(6)]                  # edges
    normals = [np.array([np.cos(np.radians(60 + 60 * i)), np.sin(np.radians(60 + 60 * i))]) for i in range(6)]

    def proj(t):
        best, bd = None, np.inf
        for (p, q) in E:
            d = q - p
            u = np.clip((t - p) @ d / (d @ d), 0, 1)
            z = p + u * d
            if np.linalg.norm(t - z) < bd:
                best, bd = z, np.linalg.norm(t - z)
        return best

    L = 2.0
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for i, (p, q) in enumerate(E):                                   # region boundaries
        n = normals[i]
        for c in (p, q):
            ax.plot([c[0], c[0] + L * n[0]], [c[1], c[1] + L * n[1]], color=GRID, lw=1.2, zorder=0)
    # normal cone at the corner V[0]: between the outward normals of its two edges (E[5], E[0])
    c0, n_a, n_b = V[0], normals[5], normals[0]
    ax.add_patch(plt.Polygon([c0, c0 + L * n_a, c0 + L * (n_a + n_b), c0 + L * n_b], facecolor=SQP_COLOR,
                             alpha=0.13, lw=0, zorder=0))
    ax.add_patch(plt.Polygon(V, facecolor="#e9e9e9", edgecolor=BOUND, lw=1.6, zorder=1))
    ax.text(0, 0, "feasible set", ha="center", va="center", fontsize=12, color=TEXT_2)
    pts = (c0 + 0.7 * np.array([np.cos(np.radians(35)), np.sin(np.radians(35))]),
           c0 + 0.95 * np.array([np.cos(np.radians(50)), np.sin(np.radians(50))]))
    for th, lab in zip(pts, ("previous", "small change")):
        z = proj(th)
        ax.plot([th[0], z[0]], [th[1], z[1]], color=TEXT, lw=1.2, zorder=2)
        ax.plot(*th, "o", mfc="white", mec=TEXT, mew=1.8, ms=8, zorder=3)
        ax.plot(*z, "o", color=SQP_COLOR, ms=8, zorder=4)
        ax.annotate(lab, th, xytext=(th[0] + 0.08, th[1] + 0.05), fontsize=12, color=TEXT)
    ax.text(2.3, 1.98, "same\nactive set", ha="right", va="top", fontsize=12, color=TEXT,
            linespacing=1.1)
    ax.set_xlim(-1.3, 2.35)
    ax.set_ylim(-1.2, 2.05)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "diagram_active_set.png")


def diagram_mu_schedule():
    """IPOPT's monotone barrier update (mu_init = 0.1, the setting we use):
    mu+ = max(tol/10, min(kappa * mu, mu^theta)), kappa = 0.2, theta = 1.5,
    at most one decrease per iteration (mu_allow_fast_monotone_decrease = no)."""
    mu0, kappa, theta, tol = 0.1, 0.2, 1.5, 1e-6
    mus = [mu0]
    while mus[-1] >= tol:
        mus.append(max(tol / 10, min(kappa * mus[-1], mus[-1] ** theta)))
    mus = np.array(mus)
    n = len(mus) - 1
    fig, ax = plt.subplots(figsize=(4.3, 3.4))
    ax.step(np.arange(n + 1), mus, where="post", color=IP_COLOR, lw=2.4)
    ax.plot(np.arange(n + 1), mus, "o", color=IP_COLOR, ms=6)
    ax.axhline(tol, color=TEXT_2, lw=1.2)
    ax.text(0.1, tol * 1.6, r"tolerance $10^{-6}$", ha="left", va="bottom", fontsize=12.5,
            color=TEXT_2)
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_yticks([1e-1, 1e-3, 1e-5, 1e-7])
    ax.set_xticks(range(0, n + 1))
    ax.set_ylim(5e-8, 0.3)
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"barrier parameter $\mu$")
    save(fig, "diagram_mu_schedule.png")
    print(f"   mu schedule: {n} decreases from {mu0} to below {tol}")


def diagram_margin():
    fig, ax = plt.subplots(figsize=(8.6, 3.3))
    bound = 1.0
    ax.axvline(bound, color=TEXT, lw=2.2)
    ax.axvspan(bound, 1.3, color="#efefef", lw=0)
    ax.text(bound + 0.02, 3.0, "outside the\nconstraint", fontsize=13, color=TEXT_2, va="top")
    ax.text(bound - 0.02, 3.0, r"limit $q_2 \leq 1$", fontsize=13, color=TEXT, ha="right", va="top")
    err = 0.12
    for y, label, color, pred in ((2.05, "Interior point", IP_COLOR, bound - 0.2),
                                  (0.45, "SQP", SQP_COLOR, bound)):
        ax.text(0.28, y, label, fontsize=15, fontweight="bold", va="center")
        ax.plot([pred], [y], "o", color=color, ms=12, zorder=4)
        ax.text(pred - 0.025, y + 0.25, "planned", fontsize=12.5, ha="right", color=TEXT_2)
        ax.plot([pred + err], [y], "o", mfc="white", mec=color, mew=2.2, ms=12, zorder=4)
        ax.text(pred + err, y - 0.42, "actual", fontsize=12.5, ha="center", color=TEXT_2)
        ax.annotate("", xy=(pred + err - 0.012, y), xytext=(pred + 0.012, y),
                    arrowprops=dict(arrowstyle="-|>", color=TEXT_2, lw=1.6))
    # margin delta for the interior point row
    yb = 2.05 - 0.72
    ax.annotate("", xy=(bound, yb), xytext=(bound - 0.2, yb),
                arrowprops=dict(arrowstyle="<->", color=IP_COLOR, lw=1.6))
    ax.text(bound - 0.1, yb - 0.08, r"margin $\delta = s$", ha="center", va="top", fontsize=13)
    ax.set_xlim(0.25, 1.3)
    ax.set_ylim(-0.1, 3.05)
    ax.axis("off")
    save(fig, "diagram_margin.png")


def equation_ocp():
    fig = plt.figure(figsize=(9.0, 1.9))
    plt.rcParams["mathtext.fontset"] = "cm"
    # (row y, left keyword, left expression, right keyword, right expression)
    rows = [(0.80, r"$\min_{x,\,u}$", r"$V_f(x_N) + \sum_{t=0}^{N-1} \ell(x_t, u_t)$",
             r"$\min_{z}$", r"$J(z)$"),
            (0.42, r"$\mathrm{s.t.}$", r"$x_0 = x,\ \ x_{t+1} = f(x_t, u_t)$",
             r"$\mathrm{s.t.}$", r"$g(z) = 0$"),
            (0.12, "", r"$x_t \in \mathcal{X},\ \ u_t \in \mathcal{U}$", "", r"$c(z) \leq 0$")]
    for y, lk, le, rk, re in rows:
        fig.text(0.0, y, lk, fontsize=20, va="center")
        fig.text(0.1, y, le, fontsize=20, va="center")
        fig.text(0.72, y, rk, fontsize=20, va="center")
        fig.text(0.79, y, re, fontsize=20, va="center")
    fig.text(0.61, 0.44, r"$\longrightarrow$", fontsize=26, va="center", color=TEXT_2)
    save(fig, "eq_ocp_to_nlp.png")
    plt.rcParams["mathtext.fontset"] = "custom"


def main():
    os.makedirs(OUT, exist_ok=True)
    setup()
    fig_warm_start()
    fig_budget()
    fig_budget("results/exp8_early_termination_s1.6.csv", cost_thr=0.05, name="fig_budget_cost5.png")
    fig_horizon()
    fig_disturbance()
    fig_constraints()
    diagram_two_methods()
    diagram_mu_schedule()
    diagram_active_set()
    diagram_margin()
    equation_ocp()
    if os.path.exists("results/cartpole_mpc.gif"):
        shutil.copy("results/cartpole_mpc.gif", os.path.join(OUT, "cartpole_mpc.gif"))
        print("copied cartpole_mpc.gif")


if __name__ == "__main__":
    main()
