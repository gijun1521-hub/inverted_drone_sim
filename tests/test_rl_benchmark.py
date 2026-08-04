from __future__ import annotations

import unittest

from rl.benchmark_vector_env import benchmark
from rl.contracts import ActionMode, Variant


class BenchmarkTests(unittest.TestCase):
    def test_small_benchmark_returns_required_metrics(self):
        report = benchmark(32, steps=2, repeats=1, variant=Variant.VANE_ONLY, action_mode=ActionMode.DESIRED_PITCH)
        self.assertGreater(report["physics_steps_per_s"], 0.0)
        self.assertGreater(report["transitions_per_s"], 0.0)
        self.assertGreater(report["backend_array_bytes"], 0)
