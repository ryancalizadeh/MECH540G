"""MPC solver comparison (IPM vs SQP) on the cart-pole, following main.tex."""
import os

# Small dense linear algebra is much faster single-threaded (multithreaded OpenBLAS was
# ~300x slower on 180x180 solves on Windows), and single-threaded BLAS keeps the timing
# comparison against IPOPT/MUMPS (also single-threaded here) fair.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
try:
    from threadpoolctl import threadpool_limits as _limits
    _limits(1)
except ImportError:  # pragma: no cover
    pass

from .ocp import CartPoleOCP, MPCConfig, WarmStart  # noqa: E402
from .cartpole import make_plant, NX, NU  # noqa: E402
