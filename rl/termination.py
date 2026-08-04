"""Online training termination with PR #25-compatible evaluation semantics."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

try:
    from ..analysis.variant_controller_optimizer import detect_settling_time, target_crossing_count
    from ..config import RigidBodyConfig
    from ..safety import check_safety
except ImportError:  # pragma: no cover
    from analysis.variant_controller_optimizer import detect_settling_time, target_crossing_count
    from config import RigidBodyConfig
    from safety import check_safety


STRICT_POSITION_BAND_M = 0.025
STRICT_VELOCITY_BAND_M_S = 0.03
STRICT_DWELL_S = 0.75
MEANINGFUL_CROSSING_DEADBAND_M = 0.01


@dataclass
class OnlineTrackers:
    dwell_s: float = 0.0
    crossing_count: int = 0
    last_non_deadband_sign: int = 0

    def reset(self) -> None:
        self.dwell_s = 0.0
        self.crossing_count = 0
        self.last_non_deadband_sign = 0

    def update(self, position_error: float, horizontal_velocity: float, dt: float) -> None:
        in_band = abs(position_error) <= STRICT_POSITION_BAND_M and abs(horizontal_velocity) <= STRICT_VELOCITY_BAND_M_S
        self.dwell_s = self.dwell_s + float(dt) if in_band else 0.0
        if abs(position_error) > MEANINGFUL_CROSSING_DEADBAND_M:
            sign = 1 if position_error > 0.0 else -1
            if self.last_non_deadband_sign and sign != self.last_non_deadband_sign:
                self.crossing_count += 1
            self.last_non_deadband_sign = sign


def strict_settling_from_history(times, errors, velocities, event_time_s: float):
    """Reuse the authoritative final-suffix detector rather than duplicate it."""
    return detect_settling_time(
        times,
        errors,
        velocities,
        event_time_s=event_time_s,
        position_band_m=STRICT_POSITION_BAND_M,
        velocity_band_m_s=STRICT_VELOCITY_BAND_M_S,
        required_duration_s=STRICT_DWELL_S,
    )


def terminal_reason(
    *,
    state: np.ndarray,
    cfg: RigidBodyConfig,
    trackers: OnlineTrackers,
    allow_second_crossing: bool = False,
) -> str:
    state = np.asarray(state, dtype=float)
    if not np.all(np.isfinite(state)):
        return "non-finite state"
    safety = check_safety(state, cfg)
    if safety.crashed:
        return safety.reason
    if abs(float(state[2])) >= math.radians(85.0):
        return "pitch divergence"
    if state.size > 8:
        mm = cfg.moving_mass
        if abs(float(state[8])) > abs(mm.max_offset_m) + 1e-10:
            return "moving-mass rail violation"
        if abs(float(state[9])) > abs(mm.max_rate_m_s) + 1e-10:
            return "moving-mass rate violation"
    if not allow_second_crossing and trackers.crossing_count >= 2:
        return "second meaningful crossing"
    return ""


def histories_crossing_count(errors: np.ndarray) -> int:
    return target_crossing_count(errors, deadband=MEANINGFUL_CROSSING_DEADBAND_M)
