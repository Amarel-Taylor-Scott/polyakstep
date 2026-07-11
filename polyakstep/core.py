"""polyakstep — the (stochastic) Polyak step size for gradient descent (numpy).

The Polyak step sets the learning rate from the current loss gap and gradient
norm — no learning rate to tune:

    alpha = (f(x) - f_star) / (c * ||grad||^2)

where ``f_star`` is a lower bound on the optimal loss (often 0 for realizable /
overparameterized problems). Intuitively it takes a big step when far above the
optimum and a small one when close, adapting to curvature for free.

Its one real requirement is a *credible* ``f_star``: overestimate it and the step
shrinks to zero above the true optimum (the descent stalls); underestimate it and
the step runs a little hot. This library measures both, and ships a safeguarded
variant (clip to ``[alpha_min, alpha_max]``, keep the step non-negative) that
bounds the damage under a wrong target or a noise floor.

Deterministic given seeded inputs. numpy only.
"""

from dataclasses import dataclass, field
from typing import List

import numpy as np

_EPS = 1e-12


def polyak_step(loss, grad_norm_sq, f_star=0.0, c=1.0,
                alpha_min=0.0, alpha_max=float("inf"), safeguard=True):
    """The Polyak step size ``(loss - f_star) / (c * ||g||^2)``.

    With ``safeguard=True`` the step is kept non-negative and clipped to
    ``[alpha_min, alpha_max]`` (the recommended default). With ``safeguard=False``
    it is the raw formula — which can go negative (if ``f_star`` overestimates the
    optimum) or blow up (if the gradient is tiny)."""
    if grad_norm_sq <= _EPS:
        return alpha_min if safeguard else 0.0
    a = (loss - f_star) / (c * grad_norm_sq)
    if safeguard:
        a = max(alpha_min, min(alpha_max, a if a > 0 else alpha_min))
    return float(a)


@dataclass
class PolyakOptimizer:
    """Gradient descent with the Polyak step size.

    ``f_star`` is a lower bound on the optimum (0 for realizable problems).
    ``c`` scales the step (``>1`` is more conservative; SPS-style). ``safeguard``
    clips to ``[alpha_min, alpha_max]`` and keeps steps non-negative.
    """
    f_star: float = 0.0
    c: float = 1.0
    alpha_min: float = 0.0
    alpha_max: float = float("inf")
    safeguard: bool = True
    alpha: float = field(default=0.0, repr=False)

    def __post_init__(self):
        if self.c <= 0:
            raise ValueError("c must be > 0")
        if self.alpha_max <= self.alpha_min:
            raise ValueError("need alpha_min < alpha_max")

    def step(self, x, loss, grad):
        """One Polyak gradient step. Needs the loss value as well as the grad."""
        x = np.asarray(x, float)
        grad = np.asarray(grad, float)
        gns = float(grad @ grad)
        self.alpha = polyak_step(float(loss), gns, self.f_star, self.c,
                                 self.alpha_min, self.alpha_max, self.safeguard)
        return x - self.alpha * grad


@dataclass
class Result:
    x: np.ndarray
    losses: List[float]
    alphas: List[float]
    diverged: bool

    @property
    def final_loss(self):
        return self.losses[-1] if self.losses else float("nan")

    def best_loss(self):
        return min(self.losses) if self.losses else float("nan")

    def iters_to(self, tol):
        for i, L in enumerate(self.losses):
            if L <= tol:
                return i
        return len(self.losses)


def minimize(loss_and_grad, x0, optimizer, steps=500, diverge_at=1e12):
    """Run ``optimizer`` (a PolyakOptimizer) on ``loss_and_grad`` from ``x0``.
    ``loss_and_grad(x) -> (loss, grad)``."""
    x = np.asarray(x0, float).copy()
    losses, alphas = [], []
    diverged = False
    for _ in range(steps):
        loss, g = loss_and_grad(x)
        losses.append(float(loss))
        if not np.isfinite(loss) or loss > diverge_at:
            diverged = True
            break
        x = optimizer.step(x, loss, g)
        alphas.append(optimizer.alpha)
        if not np.all(np.isfinite(x)):
            diverged = True
            losses.append(float("inf"))
            break
    return Result(x=x, losses=losses, alphas=alphas, diverged=diverged)


def fixed_gd(loss_and_grad, x0, lr, steps=500, diverge_at=1e12):
    """Plain gradient descent at a fixed learning rate (the thing you'd have to
    tune)."""
    x = np.asarray(x0, float).copy()
    losses = []
    diverged = False
    for _ in range(steps):
        loss, g = loss_and_grad(x)
        losses.append(float(loss))
        if not np.isfinite(loss) or loss > diverge_at:
            diverged = True
            break
        x = x - lr * g
    return Result(x=x, losses=losses, alphas=[lr] * len(losses), diverged=diverged)
