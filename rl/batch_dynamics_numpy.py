"""Vectorized rigid-body forward dynamics preserving scalar step ordering."""

from __future__ import annotations

import numpy as np

try:
    from ..config import RigidBodyConfig
except ImportError:  # pragma: no cover
    from config import RigidBodyConfig


def _vane_terms(state: np.ndarray, cfg: RigidBodyConfig) -> tuple[np.ndarray, np.ndarray]:
    delta = state[:, 7]
    thrust = state[:, 6]
    if cfg.vane_model == "linear_legacy":
        return thrust, cfg.k_vane_force * thrust * delta
    if cfg.vane_model == "nonlinear_with_axial_loss":
        return thrust * np.clip(1.0 - cfg.k_vane_axial_loss * delta * delta, 0.0, 1.0), cfg.k_vane_side * thrust * np.sin(delta)
    if cfg.vane_model == "analytical_plate":
        disk_area = np.pi * (0.5 * cfg.duct_diameter) ** 2
        side_k = cfg.vane_lift_slope * cfg.vane_efficiency * cfg.vane_count_effective * cfg.vane_area / max(float(disk_area), 1e-12)
        return thrust * np.clip(1.0 - cfg.vane_axial_loss_coefficient * delta * delta, 0.0, 1.0), side_k * thrust * np.sin(delta)
    raise ValueError(f"unknown vane_model: {cfg.vane_model}")


def moving_mass_update(state: np.ndarray, command: np.ndarray, cfg: RigidBodyConfig):
    """Array version of RigidBodySingleFan2D._moving_mass_update."""
    n = state.shape[0]
    mm = cfg.moving_mass
    if state.shape[1] < 11 or not mm.enabled:
        return state[:, 8:11].copy() if state.shape[1] >= 11 else np.zeros((n, 3)), np.zeros(n, dtype=bool)
    dt = cfg.dt
    limit = abs(float(mm.max_offset_m))
    offset, velocity = state[:, 8], state[:, 9]
    target = np.clip(command, -limit, limit)
    command_clipped = np.abs(command - target) > 1e-12
    bounded = np.clip(offset, -limit, limit)
    rail_clipped = np.abs(offset - bounded) > 1e-12
    max_rate, max_accel = max(0.0, float(mm.max_rate_m_s)), max(0.0, float(mm.max_accel_m_s2))
    if max_rate <= 0.0 or max_accel <= 0.0:
        return np.column_stack([bounded, np.zeros(n), target]), command_clipped | rail_clipped
    error = target - bounded
    done = (np.abs(error) <= 1e-12) & (np.abs(velocity) <= 1e-12)
    accel_step = max_accel * dt
    close = np.abs(error) <= accel_step * dt
    braking_speed = np.sqrt(accel_step * accel_step + 2.0 * max_accel * np.abs(error)) - accel_step
    desired_velocity = np.where(close, error / dt, np.copysign(np.minimum(max_rate, braking_speed), error))
    raw_delta_v = desired_velocity - velocity
    delta_v = np.clip(raw_delta_v, -accel_step, accel_step)
    new_velocity = np.clip(velocity + delta_v, -max_rate, max_rate)
    new_offset = bounded + new_velocity * dt
    crossed = error * (target - new_offset) <= 0.0
    can_stop = (np.abs(velocity) <= accel_step + 1e-12) & (np.abs(new_velocity) <= accel_step + 1e-12)
    snap = crossed & can_stop
    new_offset = np.where(snap, target, new_offset)
    new_velocity = np.where(snap, 0.0, new_velocity)
    beyond = np.abs(new_offset) > limit
    new_offset = np.clip(new_offset, -limit, limit)
    new_velocity = np.where(beyond, 0.0, new_velocity)
    new_offset = np.where(done, target, new_offset)
    new_velocity = np.where(done, 0.0, new_velocity)
    saturated = command_clipped | rail_clipped | (np.abs(raw_delta_v - delta_v) > 1e-12) | (np.abs(desired_velocity) >= max_rate - 1e-12) | (np.abs(new_offset) >= limit - 1e-12)
    return np.column_stack([new_offset, new_velocity, target]), saturated


def step(state: np.ndarray, thrust_dot: np.ndarray, vane_angle_dot: np.ndarray, moving_mass_target: np.ndarray, cfg: RigidBodyConfig):
    """Forward Euler/semi-implicit step in the scalar implementation's exact order."""
    state = np.asarray(state, dtype=float)
    theta, vx, vz, omega = state[:, 2], state[:, 3], state[:, 4], state[:, 5]
    thrust, vane = state[:, 6], state[:, 7]
    body_up = np.column_stack([np.sin(theta), np.cos(theta)])
    body_right = np.column_stack([np.cos(theta), -np.sin(theta)])
    axial, side = _vane_terms(state, cfg)
    thrust_force = axial[:, None] * body_up
    vane_force = side[:, None] * body_right
    drag = -cfg.translational_drag * np.column_stack([vx, vz])
    total_force = thrust_force + vane_force + np.array([0.0, -cfg.m * cfg.g]) + drag
    if cfg.moving_mass.use_total_com_geometry:
        q = state[:, 8] if state.shape[1] >= 11 else np.zeros(state.shape[0])
        mm = cfg.moving_mass
        com_right = mm.mass_kg * q / cfg.m
        com_up = np.full(state.shape[0], mm.mass_kg * mm.moving_mass_body_up_offset_m / cfg.m)
        thrust_arm = -com_right[:, None] * body_right - com_up[:, None] * body_up
        vane_arm = -com_right[:, None] * body_right + (-cfg.l - com_up)[:, None] * body_up
    else:
        thrust_arm = np.zeros_like(body_up)
        vane_arm = -cfg.l * body_up
    thrust_moment = thrust_arm[:, 1] * thrust_force[:, 0] - thrust_arm[:, 0] * thrust_force[:, 1]
    vane_moment = vane_arm[:, 1] * vane_force[:, 0] - vane_arm[:, 0] * vane_force[:, 1]
    legacy_mass = np.zeros(state.shape[0])
    if cfg.moving_mass.enabled and cfg.moving_mass.use_legacy_gravity_offset_moment and state.shape[1] >= 11:
        legacy_mass = cfg.moving_mass.mass_kg * cfg.g * state[:, 8]
    xdd = total_force[:, 0] / cfg.m
    zdd = total_force[:, 1] / cfg.m
    thetadd = (thrust_moment + vane_moment - cfg.angular_damping * omega + legacy_mass) / cfg.Iyy
    dt = cfg.dt
    out = state.copy()
    out[:, 3] = vx + xdd * dt
    out[:, 4] = vz + zdd * dt
    out[:, 5] = omega + thetadd * dt
    out[:, 6] = np.clip(thrust + thrust_dot * dt, 0.0, cfg.T_max)
    out[:, 7] = np.clip(vane + vane_angle_dot * dt, -cfg.vane_angle_max, cfg.vane_angle_max)
    out[:, 0] = state[:, 0] + out[:, 3] * dt
    out[:, 1] = state[:, 1] + out[:, 4] * dt
    out[:, 2] = state[:, 2] + out[:, 5] * dt
    moving, saturated = moving_mass_update(state, moving_mass_target, cfg)
    if out.shape[1] >= 11:
        out[:, 8:11] = moving
    return out, saturated


def safety_reasons(state: np.ndarray, cfg: RigidBodyConfig) -> np.ndarray:
    """String reasons compatible with the scalar safety order."""
    reasons = np.full(state.shape[0], "", dtype=object)
    finite = np.all(np.isfinite(state), axis=1)
    reasons[~finite] = "non-finite state"
    theta = state[:, 2]
    body_up_z = np.cos(theta)
    body_right_z = -np.sin(theta)
    min_z = state[:, 1] - cfg.l * body_up_z - 0.5 * cfg.W * np.abs(body_right_z)
    mask = (reasons == "") & (min_z <= 0.0)
    reasons[mask] = "ground contact"
    mask = (reasons == "") & (np.abs(state[:, 0]) > cfg.x_limit_abs)
    reasons[mask] = "x limit exceeded"
    mask = (reasons == "") & ((state[:, 1] < cfg.z_limit_min) | (state[:, 1] > cfg.z_limit_max))
    reasons[mask] = "z limit exceeded"
    mask = (reasons == "") & (np.abs(state[:, 2]) > cfg.theta_limit_abs)
    reasons[mask] = "theta limit exceeded"
    mask = (reasons == "") & (np.maximum(np.abs(state[:, 3]), np.abs(state[:, 4])) > cfg.velocity_limit_abs)
    reasons[mask] = "velocity limit exceeded"
    mask = (reasons == "") & (np.abs(state[:, 5]) > cfg.omega_limit_abs)
    reasons[mask] = "omega limit exceeded"
    return reasons
