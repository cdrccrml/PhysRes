import unittest
import numpy as np
from prc.model import PhysRes
from physres_rcbench.adapter import states


class Parity(unittest.TestCase):
    def test_reset_and_washout(self):
        u = np.random.RandomState(3).rand(80, 3)
        w = np.random.RandomState(7).uniform(0, 0.5, (3, 16))
        params = dict(N=16, x0=0.2, lamda=2, alpha=3, tau=2)
        for mode in ("minmax", "sinewave"):
            ref = PhysRes(u, Win=w, **params).Run(mode, verbose=False)
            for init in (dict(seed=7), dict(Win=w)):
                actual = states(u, normalization=mode, washout=5, **params, **init)
                np.testing.assert_array_equal(actual, ref[5:])

    def test_native_narma2(self):
        from rcbench.tasks.narma import NarmaEvaluator
        u = np.random.RandomState(42).uniform(0, 0.5, 2100)
        u[100:102] = [0, 0.5]  # Fix RCbench scaling bounds in training.
        x = states(u, washout=100)
        result = NarmaEvaluator(u[100:], x, order=2).run_evaluation(
            metric="RNMSE", train_ratio=0.7, regression_alpha=1e-6)
        self.assertEqual(result["y_pred"].shape, (600,))
        self.assertTrue(np.isfinite(result["accuracy"]))
        print("RCbench NARMA2 RNMSE", result["accuracy"])
