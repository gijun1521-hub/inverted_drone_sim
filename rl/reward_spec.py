"""Decomposed reward contract and deterministic ranking fixtures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    time_cost_per_s: float = 0.08
    progress_weight: float = 2.0
    far_velocity_weight: float = 0.18
    braking_weight: float = 0.10
    near_settle_weight: float = 1.2
    second_crossing_penalty: float = 4.0
    success_bonus: float = 12.0
    failure_penalty: float = 18.0
    near_radius_m: float = 0.20


def reward_components(
    *,
    previous_error: float,
    error: float,
    vx: float,
    theta: float,
    omega: float,
    braking_margin_m: float,
    dt: float,
    crossing_count: int,
    success: bool,
    failure: bool,
    config: RewardConfig = RewardConfig(),
) -> dict[str, float]:
    direction = 1.0 if error >= 0.0 else -1.0
    toward_velocity = direction * vx
    far = abs(error) > config.near_radius_m
    r_time = -config.time_cost_per_s * dt
    r_progress = config.progress_weight * (abs(previous_error) - abs(error))
    r_velocity_far = config.far_velocity_weight * max(0.0, toward_velocity) if far and braking_margin_m > 0.0 else 0.0
    r_braking = config.braking_weight * max(0.0, -toward_velocity) if braking_margin_m <= 0.0 else 0.0
    r_near_target_settle = 0.0
    if not far:
        r_near_target_settle = -config.near_settle_weight * (error * error + vx * vx + 0.15 * theta * theta + 0.03 * omega * omega)
    r_crossing = -config.second_crossing_penalty if crossing_count >= 2 else 0.0
    r_terminal = config.success_bonus if success else (-config.failure_penalty if failure else 0.0)
    return {
        "r_time": float(r_time),
        "r_progress": float(r_progress),
        "r_velocity_far": float(r_velocity_far),
        "r_braking": float(r_braking),
        "r_near_target_settle": float(r_near_target_settle),
        "r_crossing": float(r_crossing),
        "r_terminal": float(r_terminal),
    }


def total_reward(components: Mapping[str, float]) -> float:
    return float(sum(float(value) for value in components.values()))
