from __future__ import annotations

import unittest

import numpy as np

from rl.contracts import ActionMode, CORE_OBSERVATION_FIELDS, ObservationMode, Variant
from rl.env import SingleFanRLEnv


class ScalarEnvironmentTests(unittest.TestCase):
    def test_vane_only_preserves_committed_eleven_state_geometry(self):
        env = SingleFanRLEnv(variant=Variant.VANE_ONLY)
        obs, _ = env.reset(seed=3)
        self.assertEqual(obs.shape, (14,))
        self.assertEqual(env.plant.state.shape, (11,))
        for _ in range(4):
            env.step(np.array([0.3, 1.0]))
        np.testing.assert_array_equal(env.plant.state[8:11], np.zeros(3))

    def test_all_action_modes_produce_deterministic_scalar_steps(self):
        sequence = [np.array([0.2, -0.5]), np.array([-0.4, 0.7]), np.array([0.1, 0.0])]
        for mode in ActionMode:
            left = SingleFanRLEnv(action_mode=mode, variant=Variant.MOVING_MASS_ASSIST)
            right = SingleFanRLEnv(action_mode=mode, variant=Variant.MOVING_MASS_ASSIST)
            left.reset(seed=17)
            right.reset(seed=17)
            for action in sequence:
                left.step(action)
                right.step(action)
            np.testing.assert_array_equal(left.plant.state, right.plant.state)

    def test_markov_debug_is_diagnostic_extension_of_core(self):
        core = SingleFanRLEnv(observation_mode=ObservationMode.CORE)
        debug = SingleFanRLEnv(observation_mode=ObservationMode.MARKOV_DEBUG)
        core_obs, _ = core.reset(seed=5)
        debug_obs, _ = debug.reset(seed=5)
        np.testing.assert_array_equal(core_obs, debug_obs[:14])
        self.assertGreater(debug_obs.size, core_obs.size)
        self.assertEqual(len(CORE_OBSERVATION_FIELDS), core_obs.size)
        self.assertEqual(core.observation_space.shape, (14,))
        self.assertNotIn("strict_dwell_s", CORE_OBSERVATION_FIELDS)
        self.assertNotIn("crossing_count", CORE_OBSERVATION_FIELDS)
        self.assertNotIn("reward", CORE_OBSERVATION_FIELDS)

    def test_flat_acceleration_keeps_altitude_thrust_authoritative_and_reports_telemetry(self):
        env = SingleFanRLEnv(action_mode=ActionMode.FLAT_ACCELERATION)
        env.reset(seed=1)
        expected_az, expected_thrust = env._altitude_reference(env.plant.state)
        _, _, _, _, info = env.step(np.array([0.4, 0.0]))
        self.assertAlmostEqual(env.last_thrust_cmd, expected_thrust)
        self.assertIn("estimated_side_force_angle_beta", info["flat_reference"])
        self.assertIn("inverse_residual", info["flat_reference"])
