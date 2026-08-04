from __future__ import annotations

import unittest

from analysis.optimized_variant_video_scenarios import optimized_scenarios, optimized_variants, run_optimized_variant
from rl.baselines import STRICT_SETTLING_REFERENCE_S, baseline_profile


class BaselineLockTests(unittest.TestCase):
    def test_committed_profile_hashes_are_locked(self):
        for variant in optimized_variants():
            self.assertEqual(baseline_profile(variant.key).path, variant.profile_path)

    def test_forward_strict_settling_matches_pr25_within_one_timestep(self):
        forward = next(item for item in optimized_scenarios(duration_s=12.0) if item.key == "forward_1m")
        for variant in optimized_variants():
            result = run_optimized_variant(forward, variant)
            self.assertTrue(result.metrics["pr25_strict_settled"])
            self.assertAlmostEqual(
                float(result.metrics["pr25_strict_settling_time_s"]),
                STRICT_SETTLING_REFERENCE_S[variant.key],
                delta=float(result.metrics["physics_dt_s"]) + 1e-12,
            )
