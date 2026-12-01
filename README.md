# MPC solver comparison: experiments

Code for the numerical examples (Sec. V) of *MPC Solver Comparison* (`../6b0a0b689a7b04b9ca8b5251/main.tex`):
nonlinear MPC of the cart-pole, solved with two interior point methods (IPOPT and a handmade IPM)
and two SQP methods (OpenSQP and a handmade SQP).

## Setup

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

OpenSQP ships in the LSDO lab's **modOpt**, installed from GitHub. The `modopt` package on PyPI is an
unrelated image-processing library. `six` is used by modOpt but not declared by it.

## Running

```powershell
.\venv\Scripts\python.exe run_all.py              # everything, ~10 min
.\venv\Scripts\python.exe check_solvers.py        # all four solvers reach the same KKT point
.\venv\Scripts\python.exe exp1_closed_loop.py     # Sec. V item 1
.\venv\Scripts\python.exe exp2_warm_start.py      # Sec. V item 2, Problem 1
.\venv\Scripts\python.exe exp3_budget.py          # Sec. V item 3, Problem 2 (nominal plant)
.\venv\Scripts\python.exe exp3_budget.py --disturbance 0.05   # same, with a bounded disturbance
```

Each experiment writes a figure (`.png` and `.pdf`) and the raw data (`.csv`) to `results/`, and
prints a summary table. BLAS is pinned to one thread (`mpc_compare/__init__.py`). Multithreaded
OpenBLAS was ~300x slower on these small systems on Windows, and single-threaded BLAS matches
IPOPT/MUMPS, which also runs single-threaded here.

## Layout

| File | Contents |
|---|---|
| `mpc_compare/cartpole.py` | cart-pole dynamics, Eqs. (cartpole_acc)-(cartpole_dt); optional RK4 plant |
| `mpc_compare/ocp.py` | OCP -> NLP transcription, exact derivatives (CasADi), shift warm start, uniform KKT residual |
| `mpc_compare/solvers/ipm.py` | handmade primal-dual IPM (Sec. II-B) |
| `mpc_compare/solvers/sqp.py` | handmade SQP (Sec. II-C) |
| `mpc_compare/solvers/qp.py` | handmade QP solver for the SQP subproblems (primal-dual active set) |
| `mpc_compare/solvers/ipopt_solver.py` | IPOPT via CasADi |
| `mpc_compare/solvers/opensqp_solver.py` | OpenSQP via modOpt |
| `mpc_compare/closed_loop.py` | closed-loop simulation and constraint-violation metric |
| `mpc_compare/scenarios.py` | configuration and initial states used by the experiments |

## Problem setup

| | value |
|---|---|
| model | Eq. (cartpole_dt): forward Euler, h = 0.1 s; plant = model (as in the paper) |
| horizon | N = 20, so n_z = 100 and n_g = 80 |
| stage cost | x'Qx + R u^2, Q = diag(10, 5, 0.1, 0.1), R = 0.1 |
| terminal cost / set | LQR cost-to-go x'Px (DARE of the linearization); X_f = X |
| constraints | \|u\| <= 3, \|q1\| <= 0.5 rad, -1 <= q2 <= 1 m |
| Exp. 1 & 2 initial state | x = (0.25, 0.4, 0, 0): pendulum tilted toward the near bound; the input saturates and the cart rides q2 = 1 |
| Exp. 3 initial states | `results/exp3_initial_states.csv`: grid points where the exactly solved MPC is stabilizing and violation-free, with active state constraints |
| tolerance | 1e-6 on the KKT residual for all solvers (see OpenSQP below) |
| cold start | z = 0, no multipliers (each solver initializes its multipliers its own way) |
| warm start | previous solution shifted by one stage (new tail input from the LQR law), primal and dual |

**One deviation from the paper's OCP.** The position components (q1, q2) of x_1 are not bounded.
Under forward Euler they equal q + h q̇ of the *measured* state, so no decision variable affects them.
Bounding them changes nothing when it is satisfiable. When the cart rides a bound, though, that bound
and the dynamics row of x_1 become linearly dependent (LICQ fails), and the handmade SQP's QP solver
then cycled. When the measured state is about to leave the box, the bound makes the OCP infeasible.
The bounds apply from x_2 on, where the positions depend on u_0. Set
`MPCConfig(constrain_x1_positions=True)` to restore them.

## Solvers

All four use the same exact first and second derivatives from CasADi.

### Handmade IPM (`solvers/ipm.py`)
Follows Sec. II-B literally:
- slack formulation c(z) + s = 0;
- Newton step on F_mu (Eq. ip_newton) in condensed form;
- a single step length for all variables, from the fraction-to-the-boundary rule (tau = max(0.99, 1 - mu));
- Armijo backtracking on an l1 merit function phi = J - mu sum(ln s) + rho(||g||_1 + ||c + s||_1);
- monotone mu <- 0.2 mu once ||F_mu|| <= 10 mu, at most once per iteration (Prop. 2), with mu_0 = 0.1.

The Hessian is damped (H + delta I) only when the KKT matrix has the wrong inertia, checked with an
LDL^T factorization as in IPOPT. Initialization follows IPOPT's defaults (bound push, nu = mu_0 / s).
A warm start uses the supplied multipliers, but mu_0 is **not** reduced (Remark 1).

### Handmade SQP (`solvers/sqp.py`, `solvers/qp.py`)
- Exact Hessian of the Lagrangian;
- QP subproblem (Eq. sqp_qp) solved with a primal-dual active-set method warm-started from the
  previous active set (from the warm-start multipliers on the first iteration);
- l1 exact-penalty merit with Armijo backtracking, rho > ||(lam, nu)||_inf;
- multiplier update of Eq. (sqp_update).

Inertia correction is applied to the QP's *working set*, i.e. H must be positive definite on the null
space of the dynamics **and** the active bounds, which is what SOSC requires. Making H positive definite
on the null space of the dynamics alone forced damping at the solution and destroyed the
superlinear rate. If the active-set method fails (rank-deficient working set, or cycling), the same QP
is solved with quadprog (Goldfarb-Idnani). If the linearized constraints are inconsistent, an elastic
QP with an l1 penalty on bound violations is solved instead (quadprog, then HiGHS).

### IPOPT (`solvers/ipopt_solver.py`), via CasADi 3.8.2 with MUMPS and the exact Hessian
`mu_strategy = monotone`, `mu_init = 0.1`, `tol = constr_viol_tol = dual_inf_tol = compl_inf_tol = 1e-6`.
With a warm start, `warm_start_init_point = yes`, so the primal **and** dual warm start is used.

**Advanced features disabled** (`TEXTBOOK_OPTIONS`; pass `IpoptSolver(textbook=False)` to restore them):

| option | default -> used | why |
|---|---|---|
| `mu_allow_fast_monotone_decrease` | yes -> **no** | Prop. 2 assumes at least one Newton step per barrier value. With the default, a primal-dual warm start lets mu drop several times in one iteration and skip most of the mu schedule |
| `max_soc` | 4 -> **0** | no second-order corrections (neither handmade solver has them) |
| `watchdog_shortened_iter_trigger` | 10 -> **0** | no watchdog procedure |
| `nlp_scaling_method` | gradient-based -> **none** | the handmade solvers see the unscaled problem |
| `bound_relax_factor` | 1e-8 -> **0** | iterates strictly inside the boxes, which Prop. 3 relies on |
| `acceptable_iter` | 15 -> **0** | no early exit on the looser "acceptable" tolerance |

Kept: the filter line search, the restoration phase, IPOPT's superlinear mu update, and separate
primal/dual step lengths. These cannot be switched off, or doing so would cripple IPOPT.

### OpenSQP (`solvers/opensqp_solver.py`), modOpt commit `b9c9952`
OpenSQP is a quasi-Newton SQP: damped BFGS, dense quadprog QPs, an augmented-Lagrangian merit
with a Wolfe line search, and an elastic mode for infeasible QPs.

**Changed/tuned:**

| setting | default -> used | why |
|---|---|---|
| `bfgs_init_lag_hess` | identity -> **exact Lagrangian Hessian at the initial point** (damped to PD) | the curvature must otherwise be relearned at every sampling instant. In the warm-started closed loop of Exp. 1, B_0 = I takes 9-26 iterations per OCP (about 12 in steady state); the exact B_0 takes 3 in steady state, though 30-51 in the first transient OCPs |
| `init_multipliers` | zeros -> **warm-start multipliers** | dual warm start, as for the other solvers |
| `opt_tol`, `feas_tol` | 1e-7 -> **1e-8** (= tol x 1e-2) | OpenSQP scales its tolerance by 1 + \|\|pi\|\|_inf, and the multipliers here are O(100-1000). At 1e-6 it stopped at a KKT residual of ~3e-4; at 1e-8 it reaches <= ~5e-6, comparable to the others |
| `turn_off_outputs` | False -> **True** | no output files |

Not disabled: the augmented-Lagrangian/Wolfe line search, the l1 fallback line search, and the
elastic mode. modOpt exposes no switches for them. The Hessian-vector-product BFGS enhancement
(`hvp_mode`) is off by default and left off.

OpenSQP 0.4.0 can crash inside its elastic mode (HiGHS returns no solution, then a broadcast
error). The wrapper catches this and returns OpenSQP's last accepted iterate, flagged as not converged.

## Results (`results/`)

### Exp. 1: closed loop (`exp1_closed_loop.png`)
All four solvers produce the same stable closed loop (max |X - X_IPOPT| <= 6.5e-7), with no
constraint violation. The input saturates at both +3 and -3, and the cart rides q2 = 1. All
OCPs converge (uniform KKT residual <= 5e-6).
Warm-started iterations per OCP (mean / max): handmade SQP 1.9 / 5, IPOPT 7.0 / 22,
OpenSQP 8.7 / 51, handmade IPM 9.6 / 26.

### Exp. 2: warm-start perturbation, Problem 1 (`exp2_warm_start.png`)
39 OCPs along the Exp. 1 closed loop x 3 noise draws per sigma, all solved to convergence
(100 % converged). Medians:

| sigma | IPOPT it / ms | IPM (handmade) it / ms | OpenSQP it / ms | SQP (handmade) it / ms |
|---|---|---|---|---|
| 0     | 6 / 2.7 | 9 / 11.3  | 3 / 10.0  | 2 / 5.2  |
| 0.01  | 6 / 2.7 | 9 / 11.6  | 4 / 13.7  | 2 / 5.7  |
| 0.1   | 6 / 2.8 | 9 / 12.4  | 8 / 23.8  | 3 / 7.0  |
| 0.3   | 7 / 3.0 | 12 / 16.9 | 21 / 61   | 4 / 8.8  |
| 1     | 8 / 3.6 | 17 / 24.9 | 46 / 138  | 4 / 17.1 |
| cold  | 7 / 3.1 | 9 / 12.8  | 6 / 18.0  | 3 / 4.9  |

* **Prop. 2 is confirmed.** Both IPMs need the same number of iterations whether warm-started
  (sigma <= 0.1) or cold-started (IPOPT 6 vs 7, handmade 9 vs 9). The warm start buys them nothing.
* **The SQPs exploit the warm start** (Thm. 1): 2 iterations for small sigma, rising with sigma.
  The handmade SQP beats the handmade IPM at every sigma, by 4.5x in iterations and 2.2x in time at
  sigma = 0. The advantage shrinks to ~1.5x in time at sigma = 1, as the theory predicts.
  The quasi-Newton OpenSQP loses its advantage once sigma >= 0.1.
* The cold start (z = 0) is unusually good for this mildly nonlinear OCP: the handmade SQP needs
  only 3 iterations from it, so a perturbed warm start (sigma >= 0.3) is *worse* than no warm start.
* Wall time across implementations is not comparable: IPOPT is compiled C++ and the others are
  Python. Compare the handmade IPM with the handmade SQP (same language, same dense linear algebra,
  one KKT factorization per IPM iteration or per active-set iteration), and use iteration counts
  otherwise.

### Exp. 3: closed-loop violation vs. iteration budget, Problem 2 (`exp3_budget.png`)
8 initial states, 40 steps, cold start z = 0 at every sampling instant. Mean violation summed over time
(and runs with any violation):

| k | IPOPT | IPM (handmade) | OpenSQP | SQP (handmade) |
|---|---|---|---|---|
| 1 | 0 (0/8) | 0.026 (2/8) | 35.0 (8/8) | 0 (0/8) |
| 2 | 0 (0/8) | 0.67 (2/8)  | 0 (0/8)    | 0 (0/8) |
| 3 | 0 (0/8) | 9.16 (2/8)  | 0 (0/8)    | 0 (0/8) |
| 4 | 0 (0/8) | 0.091 (2/8) | 0 (0/8)    | 0 (0/8) |
| 5 | 0 (0/8) | 0.006 (2/8) | 0 (0/8)    | 0 (0/8) |
| >= 6 | 0 | 0 | 0 | 0 |

**The expected result (IP less violation than SQP under a small budget) is not reproduced.**
The handmade SQP never violates a constraint, even at k = 1. The reason is structural, and it is
worth fixing in the paper's discussion of Prop. 3:

1. The cart-pole dynamics are affine in u. Under forward Euler, the first-stage defect
   g_0(z) = x_1 - f(x, u_0) is therefore **affine in the decision variables** (x is a parameter).
   Any full Newton or SQP step (alpha = 1) makes g_0 = 0 exactly. "Neither method satisfies g(z) = 0
   at an intermediate iterate, so g_0(z^k) != 0" is false for SQP after its first full step.
2. The position update q_{t+1} = q_t + h q̇_t is linear, so the planned x_2 position is then exact
   too, and the SQP's (linear) bound on it holds for the plant. With alpha = 1, an SQP iterate can
   never cause a closed-loop position violation when plant = model.
3. For an IP iterate, g_0(z^k) = prod_j (1 - alpha_j) g_0(z^0). The fraction-to-the-boundary rule
   gives alpha_j < 1 in early iterations, and the cold start z = 0 has a large g_0 (|g_0| ~ |x|).
   That residual can exceed the barrier margin delta = s, which is what the handmade IPM shows at
   k <= 5. IPOPT takes separate primal and dual step lengths, reaches alpha = 1 sooner, and
   never violates.

So Prop. 3 holds, but its ||g_0|| term is ~0 for SQP and nonzero for IP, the opposite of what the
paper assumes. OpenSQP's k = 1 violation comes from a different source: its first BFGS step is
short (Wolfe line search, alpha < 1), so g_0 != 0 while the planned trajectory sits on the bound.
That is exactly the Prop. 3 mechanism, but it disappears from k = 2.

Variations tried to make the expected effect appear:
- **Other initial states and constraint sets:** same picture.
- **Plant/model mismatch** (Euler model, accurate RK4 plant): same picture.
- **RK4 prediction model** (`MPCConfig(integrator="rk4")`, plant = model, 10 initial states).
  g_0 is then not affine, and the handmade SQP *does* violate at small budgets, as Prop. 3 predicts,
  but only slightly. Mean violation sums:

  | k | IPOPT | IPM (handmade) | OpenSQP | SQP (handmade) |
  |---|---|---|---|---|
  | 1 | 0 | 6.0 | 44.1 | 0.003 |
  | 2 | 0 | 0.036 | 9.6 | ~0 |
  | 3 | 0 | 6.8 | 0 | 0 |

  IPOPT beats the handmade SQP at k <= 2, which is the expected direction, but by a tiny amount.
  The handmade IPM is far worse than either SQP.
- **Bounded velocity disturbance:** below.

#### With a bounded disturbance (`exp3_budget_w0.05.png`)
`--disturbance 0.05` adds i.i.d. uniform noise in [-0.05, 0.05] to both velocities at every step
(same realization for all solvers).

**Read the mean-based figure with care.** One initial state (IC 7) dominates it: the disturbance
drives that run into a stretch of infeasible OCPs, where each solver's infeasibility handling
(IPOPT's restoration phase, the SQPs' elastic QPs, the IPM's damped steps) decides the trajectory.
Even the converged MPCs disagree there (violation sum 0.8 to 3.3).

On the other 7 initial states, the disturbance-induced violation is small (<= 0.017) and essentially
identical for IPOPT, OpenSQP and the handmade SQP at k >= 6. The handmade IPM is sometimes much worse
at small budgets (e.g. 1.1 vs 0.014 on IC 0 at k = 6). **The disturbance gives no evidence for
the "barrier margin" effect of Prop. 3 either.** The margin s ~ mu/nu is orders of magnitude
smaller than the disturbance. Per-run data: `results/exp3_budget_w0.05.csv`.

### Suggested reframing of Problem 2 (for the authors to decide)
- State Prop. 3's consequence correctly. g_0(z^k) is zero for SQP after a full step whenever the
  first-stage dynamics are affine in (u_0, x_1), as with Euler and input-affine models. It is
  prod_j (1 - alpha_j) g_0(z^0) for IP, so short IP steps are what cause violation.
- Alternatively, use constraints that are nonlinear in the state. An example is a wall on the
  pendulum tip, q2 + sin(q1) <= b. SQP then satisfies them only through their linearization, while
  IP keeps a slack margin. That is the setting where the paper's intuition should show up.
