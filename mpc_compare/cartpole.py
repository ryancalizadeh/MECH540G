"""Cart-pole model of Sec. III-A (normalized masses, length and gravity).

State  x = (q1, q2, dq1, dq2): pendulum angle (from upright), cart position, and rates.
Input  u: horizontal force on the cart.
"""
import casadi as ca
import numpy as np

NX = 4
NU = 1


def continuous_dynamics(x, u):
    """F(x, u) of Eq. (cartpole_ct), written with CasADi so it works on SX/MX/DM."""
    q1, dq1 = x[0], x[2]
    dq2 = x[3]
    s, c = ca.sin(q1), ca.cos(q1)
    den = 1 + s**2
    ddq1 = (2 * s - c * (u + dq1**2 * s)) / den
    ddq2 = (u + dq1**2 * s - s * c) / den
    return ca.vertcat(dq1, dq2, ddq1, ddq2)


def discrete_dynamics(x, u, h):
    """Single forward-Euler step, Eq. (cartpole_dt)."""
    return x + h * continuous_dynamics(x, u)


def rk4_dynamics(x, u, h, substeps=10):
    """Zero-order-hold input, continuous dynamics integrated with `substeps` RK4 steps."""
    dt = h / substeps
    for _ in range(substeps):
        k1 = continuous_dynamics(x, u)
        k2 = continuous_dynamics(x + dt / 2 * k1, u)
        k3 = continuous_dynamics(x + dt / 2 * k2, u)
        k4 = continuous_dynamics(x + dt * k3, u)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def make_plant(h, model="euler", substeps=10):
    """Numerical plant x+ = f(x, u) used in closed-loop simulation.

    model = 'euler': the MPC prediction model itself (Eq. cartpole_dt), as in the paper.
    model = 'rk4'  : the continuous-time cart-pole under zero-order hold, integrated
                     with `substeps` RK4 steps (10 by default: an accurate 'true' plant).
    """
    xs = ca.SX.sym("x", NX)
    us = ca.SX.sym("u", NU)
    if model == "euler":
        xn = discrete_dynamics(xs, us, h)
    elif model == "rk4":
        xn = rk4_dynamics(xs, us, h, substeps)
    else:
        raise ValueError(model)
    f = ca.Function("f", [xs, us], [xn])

    def step(x, u):
        return np.asarray(f(x, u)).ravel()

    return step


def linearize(h, integrator="euler"):
    """Discrete-time linearization (A, B) about the upright equilibrium."""
    xs = ca.SX.sym("x", NX)
    us = ca.SX.sym("u", NU)
    fx = discrete_dynamics(xs, us, h) if integrator == "euler" else rk4_dynamics(xs, us, h, 1)
    A = ca.Function("A", [xs, us], [ca.jacobian(fx, xs)])(np.zeros(NX), np.zeros(NU))
    B = ca.Function("B", [xs, us], [ca.jacobian(fx, us)])(np.zeros(NX), np.zeros(NU))
    return np.asarray(A), np.asarray(B)
