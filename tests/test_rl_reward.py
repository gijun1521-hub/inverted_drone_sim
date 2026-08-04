from __future__ import annotations

import unittest

from rl.reward_spec import reward_components, total_reward


class RewardTests(unittest.TestCase):
    def _score(self, **kwargs):
        return total_reward(reward_components(dt=0.02, **kwargs))

    def test_ranking_contract(self):
        common = dict(previous_error=1.0, theta=0.0, omega=0.0, braking_margin_m=0.2, crossing_count=0, failure=False)
        a = self._score(**common, error=0.01, vx=0.0, success=True)
        b = self._score(**common, error=0.04, vx=0.0, success=False)
        c = self._score(**{**common, "crossing_count": 1}, error=-0.25, vx=-0.8, success=False)
        d = self._score(**{**common, "crossing_count": 2}, error=0.12, vx=0.6, success=False)
        e = self._score(**{**common, "crossing_count": 2}, error=0.95, vx=0.0, success=False)
        f = self._score(**{**common, "crossing_count": 2, "failure": True}, error=1.0, vx=0.0, success=False)
        self.assertGreater(a, b)
        self.assertGreater(b, c)
        self.assertGreater(c, d)
        self.assertGreater(d, e)
        self.assertGreater(e, f)
