"""NumPy implementations of the existing motor and vane-servo update order."""

from __future__ import annotations

import numpy as np


def motor_update(thrust: np.ndarray, thrust_command: np.ndarray, thrust_max: float, tau: float) -> np.ndarray:
    clipped = np.clip(thrust_command, 0.0, thrust_max)
    return (clipped - thrust) / max(float(tau), 1e-6)


def servo_update(
    *,
    vane_angle: np.ndarray,
    vane_command: np.ndarray,
    delay_queue: np.ndarray,
    angle_limit: float,
    rate_limit: float,
    tau: float,
    deadband: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Append command, then read oldest delayed command exactly as VaneServo."""
    command = np.clip(vane_command, -angle_limit, angle_limit)
    delay_queue[:, :-1] = delay_queue[:, 1:]
    delay_queue[:, -1] = command
    delayed = delay_queue[:, 0]
    error = delayed - vane_angle
    desired_rate = np.where(np.abs(error) <= deadband, 0.0, error / max(float(tau), 1e-6))
    return np.clip(desired_rate, -rate_limit, rate_limit), delayed, command
