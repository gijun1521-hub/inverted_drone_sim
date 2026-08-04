"""Policy observation contracts; internal state remains larger than observations."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from ..config import RigidBodyConfig
except ImportError:  # pragma: no cover
    from config import RigidBodyConfig

from .contracts import MARKOV_DEBUG_EXTRA_FIELDS, ObservationMode, ObservationScales


def _clip(value: float) -> float:
    return float(np.clip(value, -1.0, 1.0))


def braking_margin(target_x: float, x: float, vx: float, braking_accel: float) -> float:
    error = float(target_x - x)
    direction = 1.0 if error >= 0.0 else -1.0
    toward_speed = max(0.0, direction * float(vx))
    stopping_distance = toward_speed * toward_speed / max(2.0 * braking_accel, 1e-12)
    return abs(error) - stopping_distance


def core_observation(
    *,
    state: np.ndarray,
    target_x: float,
    target_z: float,
    previous_primary_action: float,
    previous_allocation_action: float,
    cfg: RigidBodyConfig,
    scales: ObservationScales,
    braking_accel: float,
) -> np.ndarray:
    """Return the approved 14-value PPO default observation."""
    state = np.asarray(state, dtype=float)
    q = float(state[8]) if state.size > 8 else 0.0
    qdot = float(state[9]) if state.size > 9 else 0.0
    qtarget = float(state[10]) if state.size > 10 else 0.0
    mm = cfg.moving_mass
    margin = braking_margin(target_x, float(state[0]), float(state[3]), braking_accel)
    return np.asarray(
        [
            _clip((target_x - float(state[0])) / scales.horizontal_error_m),
            _clip(float(state[3]) / scales.horizontal_velocity_m_s),
            _clip((target_z - float(state[1])) / scales.altitude_error_m),
            _clip(float(state[4]) / scales.vertical_velocity_m_s),
            _clip(float(state[2]) / max(cfg.theta_max, 1e-12)),
            _clip(float(state[5]) / max(cfg.omega_target_max, 1e-12)),
            _clip(float(state[6]) / max(cfg.T_max, 1e-12)),
            _clip(float(state[7]) / max(cfg.vane_angle_max, 1e-12)),
            _clip(q / max(abs(mm.max_offset_m), 1e-12)),
            _clip(qdot / max(abs(mm.max_rate_m_s), 1e-12)),
            _clip(qtarget / max(abs(mm.max_offset_m), 1e-12)),
            _clip(previous_primary_action),
            _clip(previous_allocation_action),
            _clip(margin / scales.braking_margin_m),
        ],
        dtype=np.float32,
    )


def markov_debug_observation(
    *,
    core: np.ndarray,
    rate_integrator: float,
    rate_last_error: float,
    last_omega_target: float,
    integrator_inhibited: bool,
    servo_delay_queue: np.ndarray,
    cfg: RigidBodyConfig,
) -> np.ndarray:
    """Augment core only with control/actuator sufficient-state diagnostics.

    Settling, crossing, terminal bookkeeping, and reward accumulators are
    intentionally excluded from both policy observation contracts.
    """
    _ = MARKOV_DEBUG_EXTRA_FIELDS  # documents the stable public contract.
    queue = np.asarray(servo_delay_queue, dtype=float).reshape(-1)
    extra = np.concatenate(
        [
            np.asarray(
                [
                    _clip(rate_integrator / 0.15),
                    _clip(rate_last_error / max(cfg.omega_target_max, 1e-12)),
                    _clip(last_omega_target / max(cfg.omega_target_max, 1e-12)),
                    float(bool(integrator_inhibited)),
                ],
                dtype=np.float32,
            ),
            np.clip(queue / max(cfg.vane_angle_max, 1e-12), -1.0, 1.0).astype(np.float32),
        ]
    )
    return np.concatenate([np.asarray(core, dtype=np.float32), extra.astype(np.float32)])


def observation(
    mode: ObservationMode | str, **kwargs: Any) -> np.ndarray:
    mode = ObservationMode(mode)
    core_keys = {
        "state", "target_x", "target_z", "previous_primary_action", "previous_allocation_action",
        "cfg", "scales", "braking_accel",
    }
    core = core_observation(**{key: kwargs[key] for key in core_keys})
    if mode is ObservationMode.CORE:
        return core
    return markov_debug_observation(
        core=core,
        rate_integrator=kwargs["rate_integrator"],
        rate_last_error=kwargs["rate_last_error"],
        last_omega_target=kwargs["last_omega_target"],
        integrator_inhibited=kwargs["integrator_inhibited"],
        servo_delay_queue=kwargs["servo_delay_queue"],
        cfg=kwargs["cfg"],
    )
