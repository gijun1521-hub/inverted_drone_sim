"""Vectorized lower-loop formulas matching the scalar RL reference environment."""

from __future__ import annotations

import numpy as np

try:
    from ..config import ControllerConfig, RigidBodyConfig
except ImportError:  # pragma: no cover
    from config import ControllerConfig, RigidBodyConfig


def altitude_reference(state: np.ndarray, target_z: np.ndarray, cfg: RigidBodyConfig, controller: ControllerConfig):
    desired_vz = np.clip(
        controller.psc_posz_p * (target_z - state[:, 1]),
        -controller.pilot_speed_dn_ms,
        controller.pilot_speed_up_ms,
    )
    desired_az = np.clip(
        controller.psc_velz_p * (desired_vz - state[:, 4]),
        -controller.pilot_accel_z_mss,
        controller.pilot_accel_z_mss,
    )
    thrust = cfg.m * (cfg.g + desired_az) / np.maximum(0.2, np.cos(state[:, 2]))
    return desired_az, np.clip(thrust, 0.0, cfg.T_max)


def attitude_rate_update(
    *,
    state: np.ndarray,
    theta_target: np.ndarray,
    last_omega_target: np.ndarray,
    integrator: np.ndarray,
    last_error: np.ndarray,
    integrator_inhibited: np.ndarray,
    cfg: RigidBodyConfig,
    controller: ControllerConfig,
    dt: float,
    moment_limit: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    angle_error = (theta_target - state[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
    omega_command = np.clip(controller.atc_ang_pit_p * angle_error, -cfg.omega_target_max, cfg.omega_target_max)
    max_delta = cfg.alpha_target_max * dt
    omega_target = np.clip(omega_command, last_omega_target - max_delta, last_omega_target + max_delta)
    error = omega_target - state[:, 5]
    derivative = (error - last_error) / max(dt, 1e-6)
    p = controller.atc_rat_pit_p * error
    d = controller.atc_rat_pit_d * derivative
    ff = controller.atc_rat_pit_ff * omega_target
    candidate_i = integrator + np.where(integrator_inhibited, 0.0, controller.atc_rat_pit_i * error * dt)
    unclipped = p + candidate_i + d + ff
    desired = np.clip(unclipped, -moment_limit, moment_limit)
    saturated = ~np.isclose(desired, unclipped)
    update_i = (~saturated) | (np.sign(error) != np.sign(unclipped))
    new_integrator = np.where(update_i, np.clip(candidate_i, -controller.atc_rat_pit_imax, controller.atc_rat_pit_imax), integrator)
    desired = np.clip(p + new_integrator + d + ff, -moment_limit, moment_limit)
    return desired, omega_target, new_integrator, error, derivative


def mixer(desired_moment: np.ndarray, thrust: np.ndarray, cfg: RigidBodyConfig):
    actual = np.maximum(0.0, thrust)
    normal = np.maximum(actual, cfg.thrust_control_floor)
    denominator = cfg.k_moment * normal
    raw = np.divide(desired_moment, denominator, out=np.zeros_like(desired_moment), where=np.abs(denominator) >= 1e-9)
    vane = np.clip(raw, -cfg.vane_angle_max, cfg.vane_angle_max)
    achievable = cfg.k_moment * normal * vane
    physical = cfg.k_moment * actual * vane
    max_moment = abs(cfg.k_moment) * cfg.vane_angle_max
    min_thrust = np.abs(desired_moment) / max(max_moment, 1e-12)
    angle_saturated = ~np.isclose(vane, raw)
    authority_limited = actual + 1e-9 < min_thrust
    return vane, physical, angle_saturated | authority_limited


def apply_mixer_feedback(
    *,
    desired_moment: np.ndarray,
    physical_moment: np.ndarray,
    mixer_saturated: np.ndarray,
    integrator: np.ndarray,
    dt: float,
    integrator_limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    error = physical_moment - desired_moment
    inhibited = mixer_saturated & (np.sign(error) != np.sign(desired_moment))
    updated = np.where(
        mixer_saturated,
        np.clip(integrator + 0.25 * error * dt, -integrator_limit, integrator_limit),
        integrator,
    )
    return updated, inhibited
