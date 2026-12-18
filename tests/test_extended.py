import json
import unittest

import numpy as np

from physres_rcbench.compare import BENCH, encode, paired_inputs
from physres_rcbench.extended import endpoints, memory, rank_inputs, ranks


class ExtendedTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((BENCH/"comparison.json").read_text())

    def test_fixed_weights_and_resets(self):
        streams = np.random.default_rng(3).uniform(-1, 1, (3, 120))
        streams[2] = streams[0]
        for model in ("PhysRes", "ESN", "ESN+bias", "Delay"):
            actual = endpoints(model, streams, 42, self.cfg)
            np.testing.assert_array_equal(actual[0], actual[2])
            np.testing.assert_allclose(actual[1], encode(model, streams[1], 42, self.cfg)[-1],
                                       atol=1e-12, rtol=1e-12)

    def test_thresholds_and_identical_replicates(self):
        a, b = rank_inputs(42, dict(streams=8, length=4, noise_fraction=0))
        result = ranks(a, b, 1e-3)
        self.assertEqual((result["KR"], result["GR"]), (4, 1))
        x = np.diag([1., .002, .0005])
        result = ranks(x, x, 1e-3)
        self.assertEqual((result["KR"], result["GR"]), (2, 2))

    def test_nonlinear_targets_and_capacity(self):
        self.cfg.update(samples=800, nonlinear_memory=dict(max_delay=3, nu=[.1, 3.0]))
        _, v = paired_inputs(42, 100, 800)
        grid = memory(v, encode("Delay", v, 42, self.cfg), 42, self.cfg)
        self.assertEqual(len(grid), 6)
        np.testing.assert_allclose(grid.capacity, np.maximum(0, 1-grid.nmse))
        self.assertGreater(grid[grid.nu == .1].capacity.min(), .999)
