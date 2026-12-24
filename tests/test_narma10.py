import json
import unittest

import numpy as np
from rcbench.tasks.narma import NarmaEvaluator
from sklearn.linear_model import Ridge

from physres_rcbench.compare import BENCH, encode, paired_inputs
from physres_rcbench.narma10 import SIZES, benchmark_input, original_target, readouts


class Narma10Tests(unittest.TestCase):
    def test_target_history(self):
        u = np.random.default_rng(42).uniform(0, .45, 600)
        y = original_target(u)
        np.testing.assert_array_equal(y[:420], original_target(u[:420]))
        historical = original_target(u, wrap=True)
        self.assertAlmostEqual(historical[1], .1 + 1.5*u[0]*u[-9])
        self.assertEqual(y[1], .1)
        # The original startup slices and the ten-term recurrence stay intact.
        self.assertAlmostEqual(y[2], .3*y[1] + .1)
        self.assertAlmostEqual(y[10], .3*y[9] + .05*y[9]*y[:10].sum() + 1.5*u[9]*u[0] + .1)

    def test_paired_history(self):
        cfg = json.loads((BENCH / "comparison.json").read_text())
        u = benchmark_input(42, cfg)
        w = max(SIZES)
        old, _ = paired_inputs(42, cfg["washout"], cfg["samples"])
        np.testing.assert_array_equal(u[w-cfg["washout"]:], old)
        for n in SIZES:
            delay = encode("Delay", u, 42, dict(cfg, units=n))
            np.testing.assert_array_equal(delay[w], u[w:w-n:-1])
        a, b, g, d = cfg["narma"]["10"]

        def target(v):
            return NarmaEvaluator(v, v[:, None], order=10, alpha=a, beta=b,
                                  gamma=g, delta=d).targets["narma"]

        cut = int(cfg["samples"] * cfg["train_ratio"])
        np.testing.assert_array_equal(target(u[w:])[:cut], target(u[w:w+cut]))

    def test_readout_split(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(80, 12)), rng.normal(size=80)
        scores = readouts(x, y, 50, 5, 1e-6)
        w = np.linalg.lstsq(x[:50], y[:50], rcond=1e-15)[0]
        ridge = Ridge(alpha=1e-6, solver="svd").fit(x[:50], y[:50])
        for name, pred in [("Pseudoinverse", x[55:] @ w), ("Ridge", ridge.predict(x[55:]))]:
            err = np.linalg.norm(y[55:]-pred) / np.linalg.norm(y[55:]-y[55:].mean())
            self.assertAlmostEqual(scores[name], err)
        y[50:55] += 100
        self.assertEqual(scores, readouts(x, y, 50, 5, 1e-6))
