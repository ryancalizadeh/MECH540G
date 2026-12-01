from dataclasses import dataclass, field
import time

import numpy as np
import scipy.linalg


@dataclass
class SolveResult:
    z: np.ndarray                 # primal iterate returned by the solver
    lam: np.ndarray               # equality multipliers (L = J + lam^T g + y^T z)
    y: np.ndarray                 # combined bound multipliers  y = nu_ub - nu_lb
    iters: int                    # major iterations (Newton steps / QPs solved)
    converged: bool               # solver's own convergence test passed
    time: float                   # wall-clock time of the solve [s]
    status: str = ""
    n_factor: int = -1            # KKT factorizations (handmade solvers only)
    info: dict = field(default_factory=dict)


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.t0


def kkt_inertia(K):
    """Inertia (n_pos, n_neg, n_zero) of a symmetric matrix from its LDL^T factorization."""
    _, d, _ = scipy.linalg.ldl(K, lower=True)
    n = d.shape[0]
    pos = neg = zero = 0
    i = 0
    while i < n:
        if i + 1 < n and d[i + 1, i] != 0.0:
            a, b, c = d[i, i], d[i + 1, i], d[i + 1, i + 1]
            det = a * c - b * b
            if det < 0:
                pos += 1; neg += 1
            elif det > 0:
                if a + c > 0:
                    pos += 2
                else:
                    neg += 2
            else:
                zero += 1
                if a + c > 0:
                    pos += 1
                elif a + c < 0:
                    neg += 1
                else:
                    zero += 1
            i += 2
        else:
            v = d[i, i]
            if v > 0:
                pos += 1
            elif v < 0:
                neg += 1
            else:
                zero += 1
            i += 1
    return pos, neg, zero


def assemble_kkt(H, A):
    n, m = H.shape[0], A.shape[0]
    K = np.zeros((n + m, n + m))
    K[:n, :n] = H
    K[:n, n:] = A.T
    K[n:, :n] = A
    return K


def regularize_kkt(H, A, delta0=1e-4, delta_max=1e10, factor=10.0):
    """Inertia correction (Nocedal & Wright Sec. 19.3; IPOPT): smallest delta in
    {0, delta0 * factor^k} such that [[H + delta I, A^T], [A, 0]] has inertia (n, m, 0),
    i.e. H + delta I is positive definite on the null space of A.

    Returns (K, delta) with K the regularized KKT matrix.
    """
    n, m = H.shape[0], A.shape[0]
    K = assemble_kkt(H, A)
    if kkt_inertia(K) == (n, m, 0):
        return K, 0.0
    delta = delta0
    diag = np.arange(n)
    while delta <= delta_max:
        Kd = K.copy()
        Kd[diag, diag] += delta
        if kkt_inertia(Kd) == (n, m, 0):
            return Kd, delta
        delta *= factor
    # Numerically hopeless (e.g. huge barrier terms on an infeasible OCP): return the most
    # heavily damped matrix, which yields a short, gradient-like step instead of aborting.
    return Kd, delta / factor


def make_positive_definite(H, delta0=1e-4, delta_max=1e8):
    """Return (H + delta*I, delta), with the smallest delta in {0, delta0*10^k} making it PD.

    This is the 'damped' Hessian of Sec. II-C, used only when the exact Hessian is indefinite.
    It also returns the Cholesky factor for convenience.
    """
    n = H.shape[0]
    if not np.all(np.isfinite(H)):
        raise np.linalg.LinAlgError("non-finite Hessian")
    try:
        Lc = np.linalg.cholesky(H)
        return H, 0.0, Lc
    except np.linalg.LinAlgError:
        pass
    delta = delta0
    eye = np.eye(n)
    while delta <= delta_max:
        try:
            Hd = H + delta * eye
            Lc = np.linalg.cholesky(Hd)
            return Hd, delta, Lc
        except np.linalg.LinAlgError:
            delta *= 10.0
    raise np.linalg.LinAlgError("could not regularize Hessian")
