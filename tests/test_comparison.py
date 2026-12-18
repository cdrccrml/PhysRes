import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from physres_rcbench.compare import compare, encode


class ComparisonTests(unittest.TestCase):
    def test_delay_line_has_no_future_inputs(self):
        actual = encode("Delay", np.arange(1, 5), 42, {"units": 3})
        np.testing.assert_array_equal(actual, [[1, 0, 0], [2, 1, 0],
                                               [3, 2, 1], [4, 3, 2]])

    def test_paired_run(self):
        cfg = json.loads(Path("benchmarks/comparison.json").read_text())
        cfg.update(seeds=[42], samples=800, memory_delay=4, ipc_delay=2)
        with TemporaryDirectory() as directory:
            out = Path(directory)
            compare(cfg, out)
            scores = pd.read_csv(out / "scores.csv").set_index("model")
            self.assertEqual(list(scores.index), ["PhysRes", "ESN", "ESN+bias", "Delay"])
            self.assertAlmostEqual(scores.loc["Delay", "MC"], 4)
            pred = pd.read_csv(out / "predictions.csv")
            self.assertEqual(len(pred), 240)
            y = pred["NARMA10"]
            for model in scores.index:
                err = np.sqrt(np.mean((y - pred["NARMA10_" + model])**2)) / np.std(y)
                self.assertAlmostEqual(err, scores.loc[model, "NARMA10"])

    def test_shift_sweep(self):
        cfg = json.loads(Path("benchmarks/comparison.json").read_text())
        cfg.update(seeds=[42], samples=800, memory_delay=4, ipc_delay=2, lambda_sweep=[0, 1, 50])
        with TemporaryDirectory() as directory:
            out = Path(directory)
            compare(cfg, out, sweep=True)
            scores = pd.read_csv(out / "scores.csv")
            self.assertEqual(scores.lamda.tolist(), [0, 1, 50])
            self.assertEqual(cfg["physres"]["lamda"], 1)
            self.assertTrue(scores.effective_rank.between(1, cfg["units"]).all())
            pred = pd.read_csv(out / "predictions.csv")
            for shift in cfg["lambda_sweep"]:
                self.assertIn(f"NARMA10_lambda_{shift}", pred)

    def test_effective_rank(self):
        from physres_rcbench.compare import effective_rank
        self.assertAlmostEqual(effective_rank(np.eye(4)), 4)
        self.assertAlmostEqual(effective_rank(np.ones((5, 3))), 1)
        self.assertEqual(effective_rank(np.zeros((5, 3))), 0)
