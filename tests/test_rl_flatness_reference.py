from __future__ import annotations

import unittest

import numpy as np

from rl.baselines import load_baseline_config
from rl.contracts import Variant
from rl.flatness_reference import acceleration_reference


class FlatReferenceTests(unittest.TestCase):
    def test_zero_vane_reduces_to_standard_force_direction(self):
        cfg, _ui, controller, _profile = load_baseline_config(Variant.VANE_ONLY)
        state = np.array([0.0, 1.0, 0.0, 0.2, 0.0, 0.0, cfg.hover_thrust, 0.0, 0.0, 0.0, 0.0])
        ref = acceleration_reference(
            cfg=cfg, controller_cfg=controller, state=state,
            desired_horizontal_acceleration=1.0, desired_vertical_acceleration=0.0,
        )
        self.assertAlmostEqual(ref.estimated_side_force_angle_beta, 0.0)
        self.assertAlmostEqual(ref.uncorrected_desired_pitch, ref.vane_corrected_desired_pitch)
        self.assertFalse(ref.reference_singular_or_infeasible)

    def test_singular_zero_force_is_flagged(self):
        cfg, _ui, controller, _profile = load_baseline_config(Variant.VANE_ONLY)
        state = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, cfg.hover_thrust, 0.0, 0.0, 0.0, 0.0])
        ref = acceleration_reference(
            cfg=cfg, controller_cfg=controller, state=state,
            desired_horizontal_acceleration=0.0, desired_vertical_acceleration=-cfg.g,
        )
        self.assertTrue(ref.reference_singular_or_infeasible)
