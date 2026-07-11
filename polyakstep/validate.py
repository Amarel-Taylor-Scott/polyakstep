"""Honest scenarios for the Polyak step.

* **Tuning-free** — on a realizable ill-conditioned quadratic (optimum 0), the
  Polyak step with ``f_star = 0`` matches the *best* hand-tuned fixed learning
  rate, while most fixed rates in a reasonable grid either diverge or crawl. No
  knob was set.
* **Target sensitivity (the honest caveat)** — overestimate ``f_star`` and the
  descent stalls *above* the true optimum (the step goes to zero there);
  set it correctly and it reaches the optimum. Polyak needs a credible lower bound.
* **Noise floor** — assume ``f_star = 0`` when the achievable minimum is a
  positive noise floor: raw Polyak keeps stepping large near the floor; the
  ``alpha_max`` cap settles closer.
* **True-negative** — on an easy realizable problem Polyak just reaches the
  optimum; no harm, and no tuning needed.

Deterministic: quadratics and noise are seeded.
"""

import numpy as np

from .core import PolyakOptimizer, fixed_gd, minimize


def realizable_quadratic(dim=40, cond=100.0, seed=0):
    """0.5 x^T diag(lam) x with condition number ``cond``; optimum 0 at x=0."""
    rng = np.random.default_rng(seed)
    lam = np.logspace(0.0, np.log10(cond), dim)
    x0 = rng.standard_normal(dim) * 5.0

    def loss_and_grad(x):
        return 0.5 * float(x @ (lam * x)), lam * x

    return loss_and_grad, x0, float(lam.max())


def noisy_quadratic(dim=40, cond=30.0, noise=0.4, seed=0):
    """Convex quadratic with additive gradient noise -> a positive noise floor;
    ``f_star = 0`` is now an *under*-estimate of the achievable loss."""
    rng = np.random.default_rng(seed)
    lam = np.logspace(0.0, np.log10(cond), dim)
    x0 = rng.standard_normal(dim) * 3.0
    ng = np.random.default_rng(seed + 9999)

    def loss_and_grad(x):
        return 0.5 * float(x @ (lam * x)), lam * x + noise * ng.standard_normal(dim)

    return loss_and_grad, x0, float(lam.max())


def tuning_free(seeds=15, cond=100.0, steps=500):
    """Polyak (no tuning) vs a grid of fixed learning rates."""
    grid = [0.01, 0.1, 0.5, 1.0, 1.9, 2.5]   # multiples of 1/L
    polyak, best_fixed, med_fixed, diverged = [], [], [], []
    for s in range(seeds):
        lg, x0, L = realizable_quadratic(cond=cond, seed=s)
        p = minimize(lg, x0, PolyakOptimizer(f_star=0.0), steps).final_loss
        finals = []
        ndiv = 0
        for k in grid:
            r = fixed_gd(lg, x0, lr=k / L, steps=steps)
            finals.append(r.final_loss if np.isfinite(r.final_loss) else float("inf"))
            ndiv += int(r.diverged)
        polyak.append(p)
        best_fixed.append(min(finals))
        finite = [f for f in finals if np.isfinite(f)]
        med_fixed.append(float(np.median(finite)) if finite else float("inf"))
        diverged.append(ndiv / len(grid))
    return {
        "polyak_median": float(np.median(polyak)),
        "best_fixed_median": float(np.median(best_fixed)),
        "median_fixed_median": float(np.median(med_fixed)),
        "frac_fixed_lrs_diverged": float(np.median(diverged)),
    }


def target_sensitivity(seeds=15, cond=50.0, steps=500):
    """Correct f_star reaches ~0; overestimating f_star stalls above the optimum."""
    correct, over = [], []
    over_target = 0.5
    for s in range(seeds):
        lg, x0, L = realizable_quadratic(cond=cond, seed=s)
        correct.append(minimize(lg, x0, PolyakOptimizer(f_star=0.0), steps).final_loss)
        over.append(minimize(lg, x0, PolyakOptimizer(f_star=over_target), steps).final_loss)
    return {
        "correct_fstar_median": float(np.median(correct)),
        "over_fstar_median": float(np.median(over)),
        "over_target": over_target,
    }


def noise_floor(seeds=30, cond=30.0, noise=0.5, steps=400):
    """Raw vs alpha_max-capped Polyak when f_star=0 under a noise floor."""
    raw, capped = [], []
    for s in range(seeds):
        lg, x0, L = noisy_quadratic(cond=cond, noise=noise, seed=s)
        raw.append(minimize(lg, x0, PolyakOptimizer(f_star=0.0, alpha_max=float("inf")),
                            steps).best_loss())
        capped.append(minimize(lg, x0, PolyakOptimizer(f_star=0.0, alpha_max=1.0 / L),
                               steps).best_loss())
    return {
        "raw_best_median": float(np.median(raw)),
        "capped_best_median": float(np.median(capped)),
    }


def true_negative(seeds=15, steps=300):
    """Easy realizable problem: Polyak reaches the optimum without tuning."""
    finals = []
    for s in range(seeds):
        lg, x0, L = realizable_quadratic(cond=3.0, seed=s)
        finals.append(minimize(lg, x0, PolyakOptimizer(f_star=0.0), steps).final_loss)
    return {"polyak_median_final": float(np.median(finals)),
            "reaches_optimum": float(np.median(finals)) < 1e-6}


def run_scenarios():
    tf = tuning_free()
    ts = target_sensitivity()
    nf = noise_floor()
    tn = true_negative()
    report = {"tuning_free": tf, "target_sensitivity": ts,
              "noise_floor": nf, "true_negative": tn}
    report["controls"] = {
        "tuning_free_matches_best_fixed": tf["polyak_median"] <= max(1e-6, 3 * tf["best_fixed_median"]),
        "most_fixed_lrs_are_worse": tf["median_fixed_median"] >= 1.0 and tf["polyak_median"] < 1e-6,
        "overestimating_fstar_stalls": ts["over_fstar_median"] >= 0.3 * ts["over_target"]
                                       and ts["correct_fstar_median"] < 0.1 * ts["over_target"],
        "cap_helps_under_noise_floor": nf["capped_best_median"] <= nf["raw_best_median"] + 1e-9,
        "no_harm_when_easy": tn["reaches_optimum"],
    }
    report["all_pass"] = all(report["controls"].values())
    return report
