from __future__ import annotations

import unittest

import numpy as np

from rl.termination import OnlineTrackers, histories_crossing_count, strict_settling_from_history


class TerminationTests(unittest.TestCase):
    def test_online_crossing_matches_authoritative_deadband_semantics(self):
        errors = np.array([0.2, 0.001, -0.2, -0.001, 0.2])
        tracker = OnlineTrackers()
        for value in errors:
            tracker.update(float(value), 1.0, 0.005)
        self.assertEqual(tracker.crossing_count, histories_crossing_count(errors))

    def test_final_suffix_rejects_late_escape(self):
        times = np.arange(0.0, 1.01, 0.1)
        error = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0])
        velocity = np.zeros_like(error)
        settling, _, settled = strict_settling_from_history(times, error, velocity, 0.0)
        self.assertFalse(settled)
        self.assertIsNone(settling)
