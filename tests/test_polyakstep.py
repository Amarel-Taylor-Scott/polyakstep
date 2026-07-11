"""polyakstep tests: the step formula, safeguards, the optimizer, and scenarios."""

import math
import os
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from polyakstep import (  # noqa: E402
    PolyakOptimizer, fixed_gd, minimize, polyak_step,
)
from polyakstep import validate  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class StepFormula(unittest.TestCase):
    def test_basic_value(self):
        # (loss - f*) / (c ||g||^2) = (1 - 0)/(1 * 4) = 0.25
        self.assertAlmostEqual(polyak_step(1.0, 4.0, f_star=0.0, c=1.0, safeguard=False), 0.25)

    def test_c_scales(self):
        self.assertAlmostEqual(polyak_step(1.0, 4.0, c=2.0, safeguard=False), 0.125)

    def test_zero_grad(self):
        self.assertEqual(polyak_step(1.0, 0.0, safeguard=False), 0.0)


class SafeguardMechanism(unittest.TestCase):
    def test_tiny_grad_raw_explodes_capped_bounded(self):
        raw = polyak_step(1.0, 1e-8, f_star=0.0, safeguard=False)
        self.assertGreater(raw, 1e5)
        capped = polyak_step(1.0, 1e-8, f_star=0.0, alpha_max=10.0, safeguard=True)
        self.assertLessEqual(capped, 10.0)

    def test_overestimated_fstar_raw_negative_guarded_zero(self):
        raw = polyak_step(0.1, 1.0, f_star=0.5, safeguard=False)
        self.assertLess(raw, 0.0)                      # negative -> uphill
        guarded = polyak_step(0.1, 1.0, f_star=0.5, alpha_min=0.0, safeguard=True)
        self.assertEqual(guarded, 0.0)                 # clamped non-negative


class Optimizer(unittest.TestCase):
    def test_converges_ill_conditioned_no_tuning(self):
        A = np.array([1.0, 1000.0])
        lg = lambda x: (0.5 * float(x @ (A * x)), A * x)
        res = minimize(lg, np.array([5.0, 5.0]), PolyakOptimizer(f_star=0.0), 1000)
        self.assertLess(res.final_loss, 1e-6)

    def test_determinism(self):
        A = np.array([1.0, 50.0, 3.0])
        lg = lambda x: (0.5 * float(x @ (A * x)), A * x)
        r1 = minimize(lg, np.array([1.0, 2.0, 3.0]), PolyakOptimizer(), 100)
        r2 = minimize(lg, np.array([1.0, 2.0, 3.0]), PolyakOptimizer(), 100)
        self.assertEqual(r1.losses, r2.losses)

    def test_overestimated_fstar_stalls(self):
        A = np.array([1.0, 20.0])
        lg = lambda x: (0.5 * float(x @ (A * x)), A * x)
        stall = minimize(lg, np.array([3.0, 3.0]), PolyakOptimizer(f_star=0.5), 500)
        self.assertGreater(stall.final_loss, 0.3)      # stuck above the true optimum (0)
        ok = minimize(lg, np.array([3.0, 3.0]), PolyakOptimizer(f_star=0.0), 500)
        self.assertLess(ok.final_loss, 1e-6)

    def test_bad_config_raises(self):
        with self.assertRaises(ValueError):
            PolyakOptimizer(c=0.0)
        with self.assertRaises(ValueError):
            PolyakOptimizer(alpha_min=1.0, alpha_max=0.5)


class Scenarios(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = validate.run_scenarios()

    def test_all_pass(self):
        self.assertTrue(self.r["all_pass"], self.r["controls"])

    def test_tuning_free(self):
        tf = self.r["tuning_free"]
        self.assertLess(tf["polyak_median"], 1e-6)
        self.assertGreaterEqual(tf["median_fixed_median"], 1.0)

    def test_target_sensitivity(self):
        ts = self.r["target_sensitivity"]
        self.assertLess(ts["correct_fstar_median"], 0.05)
        self.assertGreater(ts["over_fstar_median"], 0.3 * ts["over_target"])

    def test_true_negative(self):
        self.assertTrue(self.r["true_negative"]["reaches_optimum"])


class Cli(unittest.TestCase):
    def _run(self, args):
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([sys.executable, "-m", "polyakstep"] + args,
                              cwd=REPO, env=env, capture_output=True, text=True)

    def test_demo(self):
        r = self._run(["demo"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("ALL CONTROLS PASS", r.stdout)

    def test_help(self):
        r = self._run([])
        self.assertEqual(r.returncode, 0)
        self.assertIn("polyakstep", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
