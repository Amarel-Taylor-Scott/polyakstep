# polyakstep

> **The (stochastic) Polyak step size for gradient descent** (numpy). Set the
> learning rate from the loss gap and gradient norm — **no rate to tune**:
> `α = (f(x) − f*) / (c·‖g‖²)`. It matches the *best* hand-tuned fixed rate
> without knowing the curvature. Honest about its one real requirement — a
> credible `f*` lower bound — and ships a safeguarded variant. Deterministic.

```python
import numpy as np
from polyakstep import PolyakOptimizer, minimize

A = np.array([1.0, 1000.0])                        # ill-conditioned, optimum 0
loss_and_grad = lambda x: (0.5*float(x@(A*x)), A*x)

res = minimize(loss_and_grad, np.array([5.0, 5.0]),
               PolyakOptimizer(f_star=0.0))         # no learning rate anywhere
res.final_loss                                      # -> ~0
```

## The idea

Pick the step that would land at `f*` if the loss were linear:

```
α = (f(x) − f*) / (c · ‖∇f(x)‖²)
```

Far above the optimum the numerator is large → a big step; near the optimum it
shrinks → a small step. It adapts to curvature *for free*, so there is no
learning rate to choose. For realizable / overparameterized problems `f* = 0`;
otherwise `f*` is any credible lower bound on the optimal loss.

## What the honest study shows

`polyakstep demo`:

**1. Tuning-free — ill-conditioned realizable quadratic (cond 1000, optimum 0):**

| method | final loss |
|---|---|
| **Polyak (no tuning)** | **~1e-13** (reaches the optimum) |
| best fixed LR in a 6-point grid | ~1e-13 |
| **median** fixed LR in that grid | **19.5** |
| fixed LRs that diverged | **17%** |

Polyak, with no knob set, matches the *best* rate in the grid — while the median
choice is stuck at 19.5 and a sixth of the grid blows up. That's the whole point:
you'd have had to *know* the curvature to pick the good fixed rate; Polyak reads
it off `f` and `‖g‖`.

**2. Target sensitivity — the honest caveat.** Polyak needs a credible `f*`:

| f* | final loss |
|---|---|
| correct (`f* = 0`) | ~0 (reaches the optimum) |
| **overestimated (`f* = 0.5`)** | **0.5 — STALLS above the true optimum** |

If `f*` is set *above* the real optimum, the step goes to zero when the loss
reaches `f*`, and the descent halts there. This is not a bug to safeguard away —
it means you must supply a real lower bound. (Underestimating `f*` just runs a
touch hot and still converges.)

**3. Noise floor.** With `f* = 0` but a positive achievable floor, the
`α_max` cap gives a small, tail-safe improvement over raw Polyak.

**4. True-negative.** On an easy realizable problem Polyak simply reaches the
optimum — no harm, and again no tuning.

## The safeguard (shown deterministically)

`safeguard=True` (the default) keeps the step non-negative and clips it to
`[α_min, α_max]`. The tests demonstrate the two failure modes it catches, exactly:

- **Tiny gradient** → raw step `(1)/(1e-8) = 1e8` explodes; capped → `10`.
- **Overestimated `f*`** → raw step `(0.1 − 0.5)/1 = −0.4` goes *uphill*;
  guarded → `0`.

## Install

```bash
pip install -e .        # needs numpy
polyakstep demo
```

## API

| Symbol | Purpose |
|---|---|
| `PolyakOptimizer(f_star, c, alpha_min, alpha_max, safeguard)` | `.step(x, loss, grad) -> x_next` (needs the loss value). |
| `minimize(loss_and_grad, x0, optimizer, steps) -> Result` | Full-batch loop; `Result` has `.losses`, `.alphas`, `.final_loss`, `.best_loss()`, `.iters_to(tol)`. |
| `polyak_step(loss, grad_norm_sq, f_star, c, alpha_min, alpha_max, safeguard)` | The step formula (raw or safeguarded). |
| `fixed_gd` | The fixed-rate baseline you'd otherwise have to tune. |
| `validate.run_scenarios()` | The full honest study + control pass/fail. |

## Guarantees (each mapped to a test)

- **Step formula correct**; `c` scales it; zero-grad handled (`StepFormula`).
- **The safeguard bounds the exploding-step and negative-step failure modes**,
  shown deterministically (`SafeguardMechanism`).
- **Tuning-free**: Polyak reaches the optimum while the median fixed LR does not;
  **overestimating `f*` provably stalls**; easy problems are solved with no harm
  (`Scenarios`, `Optimizer`).
- **Deterministic**; bad configs raise (`Optimizer`).

## Limitations

- **You must supply a credible `f*`.** This is the method's defining assumption,
  not an implementation detail — overestimating it stalls the descent (demonstrated
  above). For realizable/overparameterized losses `f* = 0` is the natural choice.
- **Needs the loss value each step**, not just the gradient (that's how it reads
  the gap). Cheap here; may not be free in every setting.
- **Full-batch / deterministic-gradient validation.** The stochastic Polyak step
  (SPS) uses per-sample `f_i*` and an `α_max` cap; heavy minibatch noise and a
  misspecified `f*` interact — keep the cap on and treat deep-net use as
  experimental.
- **Scalar step**, not a per-coordinate preconditioner.

## License

MIT — see [LICENSE](LICENSE).
