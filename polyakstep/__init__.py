"""polyakstep — the (stochastic) Polyak step size for gradient descent (numpy).

Set the learning rate from the loss gap and gradient norm — no rate to tune —
with a safeguarded variant for wrong targets and noise floors.

    >>> import numpy as np
    >>> from polyakstep import PolyakOptimizer, minimize
    >>> A = np.array([1.0, 1000.0])
    >>> lg = lambda x: (0.5*float(x@(A*x)), A*x)
    >>> res = minimize(lg, np.array([5.0, 5.0]), PolyakOptimizer(f_star=0.0), steps=1000)
    >>> res.final_loss < 1e-8
    True
"""

from .core import (
    PolyakOptimizer,
    Result,
    fixed_gd,
    minimize,
    polyak_step,
)
from . import validate

__version__ = "0.1.0"

__all__ = [
    "PolyakOptimizer", "Result", "minimize", "polyak_step", "fixed_gd",
    "validate", "__version__",
]
