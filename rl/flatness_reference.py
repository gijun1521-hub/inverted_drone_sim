"""Flatness-inspired / inverse-dynamics-guided acceleration references.

The current full simulator is *not* claimed to be exactly differentially flat.
This causal adapter only corrects a desired force direction using the measured
vane angle, then lets the established attitude and rate loops track it.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

try:
    from ..config import ControllerConfig, RigidBodyConfig
except ImportError:  # pragma: no cover
    from config import ControllerConfig, RigidBodyConfig


@dataclass(frozen=True)
class FlatAccelerationReference:
    uncorrected_desired_pitch: float
    vane_corrected_desired_pitch: float
    estimated_side_force_angle_beta: float
    reference_force_magnitude: float
    corrected_thrust_reference: float
    inverse_residual: float
    reference_clipped: bool
    reference_singular_or_infeasible: bool


def vane_force_terms(cfg: RigidBodyConfig, vane_angle: float) -> tuple[float, float]:
    """Return axial efficiency and side-force coefficient for current model."""
    delta = float(vane_angle)
    if cfg.vane_model == "linear_legacy":
        return 1.0, float(cfg.k_vane_force * delta)
    if cfg.vane_model == "nonlinear_with_axial_loss":
        return float(np.clip(1.0 - cfg.k_vane_axial_loss * delta * delta, 0.0, 1.0)), float(
            cfg.k_vane_side * np.sin(delta)
        )
    if cfg.vane_model == "analytical_plate":
        disk_area = np.pi * (0.5 * cfg.duct_diameter) ** 2
        area_ratio = cfg.vane_count_effective * cfg.vane_area / max(float(disk_area), 1e-12)
        side = cfg.vane_lift_slope * cfg.vane_efficiency * area_ratio * np.sin(delta)
        axial = float(np.clip(1.0 - cfg.vane_axial_loss_coefficient * delta * delta, 0.0, 1.0))
        return axial, float(side)
    raise ValueError(f"unknown vane_model: {cfg.vane_model}")


def acceleration_reference(
    *,
    cfg: RigidBodyConfig,
    controller_cfg: ControllerConfig,
    state: np.ndarray,
    desired_horizontal_acceleration: float,
    desired_vertical_acceleration: float,
    disturbance_force: np.ndarray | None = None,
) -> FlatAccelerationReference:
    """Produce a causal, current-vane corrected pitch reference.

    It intentionally does not replace the authoritative altitude-controller
    thrust command in the first RL foundation PR.
    """
    state = np.asarray(state, dtype=float)
    vx, vz, vane_angle = float(state[3]), float(state[4]), float(state[7])
    disturbance = np.zeros(2, dtype=float) if disturbance_force is None else np.asarray(disturbance_force, dtype=float)
    if disturbance.shape != (2,):
        raise ValueError("disturbance_force must have shape (2,)")
    force = cfg.m * np.array(
        [float(desired_horizontal_acceleration), float(desired_vertical_acceleration) + cfg.g], dtype=float
    ) + cfg.translational_drag * np.array([vx, vz], dtype=float) - disturbance
    magnitude = float(np.linalg.norm(force))
    uncorrected = math.atan2(float(force[0]), float(force[1])) if magnitude > 1e-12 else 0.0
    eta, sigma = vane_force_terms(cfg, vane_angle)
    beta = math.atan2(sigma, eta)
    raw_corrected = uncorrected - beta
    limit = min(controller_cfg.loit_angle_max, controller_cfg.atc_angle_max, cfg.theta_max)
    corrected = float(np.clip(raw_corrected, -limit, limit))
    q = math.hypot(eta, sigma)
    singular = magnitude <= 1e-12 or q <= 1e-12
    thrust_ref = float(magnitude / q) if not singular else 0.0
    infeasible = thrust_ref > cfg.T_max + 1e-12 or abs(raw_corrected) > limit + 1e-12
    clipped = bool(infeasible or corrected != raw_corrected)
    body_up = np.array([math.sin(corrected), math.cos(corrected)], dtype=float)
    body_right = np.array([math.cos(corrected), -math.sin(corrected)], dtype=float)
    reconstructed = thrust_ref * (eta * body_up + sigma * body_right)
    residual = float(np.linalg.norm(force - reconstructed))
    return FlatAccelerationReference(
        uncorrected_desired_pitch=float(uncorrected),
        vane_corrected_desired_pitch=corrected,
        estimated_side_force_angle_beta=float(beta),
        reference_force_magnitude=magnitude,
        corrected_thrust_reference=thrust_ref,
        inverse_residual=residual,
        reference_clipped=clipped,
        reference_singular_or_infeasible=bool(singular or infeasible),
    )
