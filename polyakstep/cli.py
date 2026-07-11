"""polyakstep command-line interface.

``polyakstep demo`` runs the honest scenarios — tuning-free convergence, the
target-sensitivity caveat, the noise-floor cap, and the easy true-negative — and
self-checks.
"""

import argparse
import sys

from .validate import run_scenarios


def cmd_demo(args, out=sys.stdout):
    out.write("polyakstep demo — the Polyak step size (no learning rate to tune)\n\n")
    r = run_scenarios()

    tf = r["tuning_free"]
    out.write("Tuning-free (ill-conditioned realizable quadratic, optimum 0):\n")
    out.write("  Polyak (no tuning) final loss:   %.2e\n" % tf["polyak_median"])
    out.write("  best fixed LR in the grid:        %.2e\n" % tf["best_fixed_median"])
    out.write("  MEDIAN fixed LR in the grid:      %.2f   (%.0f%% of the grid diverged)\n"
              % (tf["median_fixed_median"], 100 * tf["frac_fixed_lrs_diverged"]))
    out.write("  -> Polyak matches the best rate without knowing the curvature.\n\n")

    ts = r["target_sensitivity"]
    out.write("Target sensitivity (the honest caveat) — you must supply a credible f*:\n")
    out.write("  correct f*=0:              final %.2e  (reaches the optimum)\n"
              % ts["correct_fstar_median"])
    out.write("  overestimated f*=%.2f:      final %.2e  (STALLS above the optimum)\n"
              % (ts["over_target"], ts["over_fstar_median"]))

    nf = r["noise_floor"]
    out.write("\nNoise floor (f*=0 under a positive floor): best loss reached\n")
    out.write("  raw Polyak %.4f  vs  alpha_max-capped %.4f  (cap gives a small, tail-safe gain)\n"
              % (nf["raw_best_median"], nf["capped_best_median"]))

    out.write("\n  Controls:\n")
    for name, ok in r["controls"].items():
        out.write("    [%s] %s\n" % ("PASS" if ok else "FAIL", name))
    out.write("\n  %s\n" % ("ALL CONTROLS PASS" if r["all_pass"] else "SOME CONTROLS FAILED"))
    return 0 if r["all_pass"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="polyakstep",
        description="The (stochastic) Polyak step size for gradient descent.")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo", help="run the honest scenarios and self-check")
    args = p.parse_args(argv)
    if args.cmd == "demo":
        return cmd_demo(args)
    p.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
