"""Experiment 7 (how constrained the problem is, wall time): interior point vs. active-set
QP solvers on the QPs that SQP solves, as the number of active constraints grows.

Within one SQP iteration, all of the inequality handling happens in the QP solver, so this
compares the two ways of handling inequalities head-on, with mature compiled solvers on both
sides (so wall time is a fair measure):

  interior point : Clarabel (Rust), PIQP (C++, sparse backend)
  active set     : quadprog (Goldfarb-Idnani, Fortran/C), DAQP (dual active set, C)

QPs: the same OCPs as Exp. 6 (N = 20, input limit |u| <= u_max for u_max from 3 to 1.25 N, 28
initial states, every other sampling instant of a reference closed loop).  Each QP is the one
a real-time SQP solves at that sampling instant: the OCP linearized at the shifted previous
solution, with the Gauss-Newton Hessian (the cost Hessian, positive definite here):

    min_p  1/2 p' H p + grad J(z)' p   s.t.   A p = -g(z),   lb - z <= p <= ub - z.

Every solver starts from scratch (no warm start).  Wall time includes each solver's setup,
not the conversion of the data into its input format; each QP is solved 3 times and the
fastest run is kept.  The x-axis is the number of active bounds at the QP solution
(from quadprog's active set).  Solutions are checked against quadprog.

Outputs: results/exp7_qp_wall_time.{png,pdf,csv}
"""
import argparse
import csv
import os
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

U_MAX = [3.0, 2.5, 2.0, 1.75, 1.5, 1.25]
EXACT = 500
REPEATS = 3
BINS = [(0, 0), (1, 4), (5, 8), (9, 12), (13, 16), (17, 20), (21, 99)]
SOLVERS = ["Clarabel", "PIQP", "quadprog", "DAQP"]
FAMILY = {"Clarabel": "interior point", "PIQP": "interior point",
          "quadprog": "active set", "DAQP": "active set"}


# ---------------------------------------------------------------------------------------
# solver wrappers: prepare(qp) does the format conversion (not timed); the returned
# closure runs setup + solve (timed) and returns (x, iterations, ok)
# ---------------------------------------------------------------------------------------
def prep_quadprog(H, q, A, b, l, u):
    import quadprog
    n, m = q.size, b.size
    il, iu = np.flatnonzero(np.isfinite(l)), np.flatnonzero(np.isfinite(u))
    C = np.hstack([A.T, np.eye(n)[:, il], -np.eye(n)[:, iu]])
    bb = np.concatenate([b, l[il], -u[iu]])
    Hc, a = np.ascontiguousarray(H), -q

    def run():
        x, _, _, its, _, iact = quadprog.solve_qp(Hc, a, C, bb, meq=m)
        return x, int(its[0] + its[1]), True, int(np.sum(iact > m))
    return run


def prep_daqp(H, q, A, b, l, u):
    import daqp
    from ctypes import c_int
    n, m = q.size, b.size
    bu = np.concatenate([np.where(np.isfinite(u), u, 1e30), b])
    bl = np.concatenate([np.where(np.isfinite(l), l, -1e30), np.full(m, -1e30)])
    sense = np.zeros(n + m, dtype=c_int)
    sense[n:] = 5                                   # equality constraints
    Hc, Ac = np.ascontiguousarray(H), np.ascontiguousarray(A)

    def run():
        x, _, flag, info = daqp.solve(Hc, q, Ac, bu, bl, sense)
        return x, int(info["iterations"]) if "iterations" in info else -1, flag > 0, -1
    return run


def prep_clarabel(H, q, A, b, l, u):
    import clarabel
    import scipy.sparse as sp
    n, m = q.size, b.size
    il, iu = np.flatnonzero(np.isfinite(l)), np.flatnonzero(np.isfinite(u))
    P = sp.triu(sp.csc_matrix(H), format="csc")
    I = sp.identity(n, format="csc")
    Acl = sp.vstack([sp.csc_matrix(A), I[iu], -I[il]], format="csc")
    bcl = np.concatenate([b, u[iu], -l[il]])
    cones = [clarabel.ZeroConeT(m), clarabel.NonnegativeConeT(iu.size + il.size)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False

    def run():
        sol = clarabel.DefaultSolver(P, q, Acl, bcl, cones, settings).solve()
        return np.asarray(sol.x), int(sol.iterations), str(sol.status) == "Solved", -1
    return run


def prep_piqp(H, q, A, b, l, u):
    import piqp
    import scipy.sparse as sp
    n = q.size
    Hc, Ac = sp.csc_matrix(H), sp.csc_matrix(A)      # sparse backend: ~5x faster than dense here
    G = sp.csc_matrix((0, n))
    hu = np.zeros(0)

    def run():
        s = piqp.SparseSolver()
        s.settings.verbose = False
        s.setup(Hc, q, Ac, b, G, None, hu, l, u)
        status = s.solve()
        return np.asarray(s.result.x), int(s.result.info.iter), status == piqp.PIQP_SOLVED, -1
    return run


PREP = {"Clarabel": prep_clarabel, "PIQP": prep_piqp, "quadprog": prep_quadprog, "DAQP": prep_daqp}


def timed(run):
    best, out = np.inf, None
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        out = run()
        best = min(best, time.perf_counter() - t0)
    return best, out


def collect(ics, T, stride):
    from dataclasses import replace

    from mpc_compare import CartPoleOCP
    from mpc_compare.closed_loop import simulate
    from mpc_compare.scenarios import CONFIG
    from mpc_compare.solvers import IpoptSolver

    rows = []
    for u_max in U_MAX:
        ocp = CartPoleOCP(replace(CONFIG, u_max=u_max))
        for i, x0 in enumerate(ics):
            ref = simulate(ocp, IpoptSolver(), x0, T, max_iter=EXACT, warm_start=True, keep_solutions=True)
            for t in range(1, T, stride):
                if not ref.converged[t - 1]:
                    continue
                prev = ref.sols[t - 1]
                z = ocp.shift(prev.z).z
                x_t = ref.X[t]
                _, gJ, g, A = ocp.first_order(z, x_t)
                H = ocp.hessian(z, x_t, np.zeros(ocp.ng))      # Gauss-Newton Hessian
                H = 0.5 * (H + H.T)
                l, u = ocp.lb - z, ocp.ub - z
                runs = {name: PREP[name](H, gJ, A, -g, l, u) for name in SOLVERS}
                res = {}
                for name in SOLVERS:
                    try:
                        res[name] = timed(runs[name])
                    except Exception:  # noqa: BLE001 (e.g. infeasible linearization)
                        res[name] = (np.nan, (None, -1, False, -1))
                ref_x = res["quadprog"][1][0]
                n_act = res["quadprog"][1][3]
                if ref_x is None:
                    continue
                for name in SOLVERS:
                    t_s, (x, its, ok, _) = res[name]
                    err = float(np.max(np.abs(x - ref_x))) if (x is not None and ok) else np.nan
                    rows.append(dict(solver=name, family=FAMILY[name], u_max=u_max, ic=i, t=t,
                                     n_active=n_act, time_us=t_s * 1e6, iters=its, ok=int(ok),
                                     err=err))
        print(f"  u_max = {u_max}: done ({len(rows) // len(SOLVERS)} QPs so far)", flush=True)
    return rows


def summarize_and_plot(rows, out):
    from mpc_compare.plotting import save, setup

    good = [r for r in rows if r["ok"] == 1 and r["err"] < 1e-4]
    for name in SOLVERS:
        tot = sum(1 for r in rows if r["solver"] == name)
        bad = tot - sum(1 for r in good if r["solver"] == name)
        print(f"{name:9s}: {tot - bad}/{tot} QPs solved and matching quadprog to 1e-4")
    print("\nmedian wall time [us] (median iterations) by active constraints at the QP solution")
    print(f"{'active':>7s} {'#QPs':>5s} " + " ".join(f"{n:>17s}" for n in SOLVERS))
    agg = {}
    for lo, hi in BINS:
        n_q = sum(1 for r in good if r["solver"] == "quadprog" and lo <= r["n_active"] <= hi)
        if n_q == 0:
            continue
        label = f"{lo}" if lo == hi else f"{lo}-{hi if hi < 99 else '+'}"
        line = f"{label:>7s} {n_q:5d} "
        for name in SOLVERS:
            sel = [r for r in good if r["solver"] == name and lo <= r["n_active"] <= hi]
            tm = [r["time_us"] for r in sel]
            it = [r["iters"] for r in sel]
            agg[(name, lo)] = (np.percentile(tm, [25, 50, 75]) if tm else None, len(tm))
            line += f"{np.median(tm):9.0f} ({np.median(it):4.0f})  " if tm else f"{'-':>17s}"
        print(line)

    import matplotlib.pyplot as plt
    setup()
    style = {"Clarabel": dict(color="#257de0", marker="o", ls="-"),
             "PIQP": dict(color="#00b894", marker="^", ls="-"),
             "quadprog": dict(color="#f47230", marker="s", ls="--"),
             "DAQP": dict(color="#f2a600", marker="D", ls="--")}
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    for name in SOLVERS:
        xs, q = [], []
        for lo, hi in BINS:
            v = agg.get((name, lo))
            if v and v[0] is not None and v[1] >= 10:
                xs.append(0.5 * (lo + min(hi, 24)))
                q.append(v[0])
        q = np.array(q)
        ax.plot(xs, q[:, 1], label=f"{name} ({FAMILY[name]})", **style[name])
        ax.fill_between(xs, q[:, 0], q[:, 2], color=style[name]["color"], alpha=0.12, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("active constraints at the QP solution")
    ax.set_ylabel(r"wall time per QP [$\mu$s] (median, IQR)")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.02), handlelength=2.4, fontsize=7)
    save(fig, os.path.join(out, "exp7_qp_wall_time"))
    print(f"\nwrote {out}/exp7_qp_wall_time.png/.pdf/.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--out", default="results")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    csv_path = os.path.join(args.out, "exp7_qp_wall_time.csv")
    if args.plot_only:
        rows = list(csv.DictReader(open(csv_path)))
        for r in rows:
            for k in ("ic", "t", "n_active", "iters", "ok"):
                r[k] = int(r[k])
            for k in ("u_max", "time_us", "err"):
                r[k] = float(r[k])
        summarize_and_plot(rows, args.out)
        return

    import mpc_compare  # noqa: F401  (single-threaded BLAS)
    ics = np.atleast_2d(np.loadtxt(os.path.join(args.out, "exp5_initial_states.csv"),
                                   delimiter=",", skiprows=1))
    rows = collect(ics, args.T, args.stride)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summarize_and_plot(rows, args.out)


if __name__ == "__main__":
    main()
