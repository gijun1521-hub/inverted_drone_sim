from __future__ import annotations

import unittest

import numpy as np

from rl.contracts import ActionMode, ObservationMode, Variant
from rl.env import SingleFanRLEnv
from rl.vector_env import NumpySingleFanVectorEnv


class BatchParityTests(unittest.TestCase):
    def test_single_row_matches_scalar_for_all_modes_and_variants(self):
        actions = np.array([[0.2, -0.4], [-0.6, 0.8], [0.1, 0.0], [0.7, -1.0]], dtype=float)
        for variant in Variant:
            for mode in ActionMode:
                scalar = SingleFanRLEnv(variant=variant, action_mode=mode, observation_mode=ObservationMode.MARKOV_DEBUG)
                batch = NumpySingleFanVectorEnv(1, variant=variant, action_mode=mode, observation_mode=ObservationMode.MARKOV_DEBUG)
                scalar.reset(seed=13)
                batch.reset(seed=13)
                for action in actions:
                    scalar_out = scalar.step(action)
                    batch_out = batch.step(action[None, :])
                    np.testing.assert_array_equal(scalar_out[0], batch_out[0][0])
                    self.assertEqual(scalar_out[2], bool(batch_out[2][0]))
                    self.assertEqual(scalar_out[3], bool(batch_out[3][0]))
                np.testing.assert_array_equal(scalar.plant.state, batch.state[0])
                np.testing.assert_array_equal(scalar.internal_state_full["servo_delay_queue"], batch.delay_queue[0])
                self.assertEqual(scalar._terminated_reason, batch.terminal_reason[0])

    def test_partial_reset_does_not_change_other_rows(self):
        env = NumpySingleFanVectorEnv(3)
        env.reset(seed=7)
        env.step(np.array([[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]]))
        preserved = env.state[1].copy()
        env.reset_done(np.array([True, False, True]))
        np.testing.assert_array_equal(env.state[1], preserved)
