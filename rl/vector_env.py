"""NumPy batch environment for the approved RL action contracts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from . import batch_actuators, batch_controller, batch_dynamics_numpy
from .baselines import load_baseline_config
from .contracts import ActionMode, EnvironmentTiming, ObservationMode, ObservationScales, Variant
from .reward_spec import RewardConfig
from .termination import STRICT_DWELL_S, STRICT_POSITION_BAND_M, STRICT_VELOCITY_BAND_M_S


def _gain(path: Path) -> float:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return float(raw["analysis"]["variant_controller_optimization"]["selected_candidate"]["moving_mass_assist_gain_m_per_Nm"])


class NumpySingleFanVectorEnv:
    """Float64 batched counterpart of :class:`SingleFanRLEnv`.

    It preserves the scalar RL reference's scheduling and forward physics order;
    it is not a replacement for existing simulator modules.
    """

    def __init__(
        self,
        num_envs: int,
        *,
        variant: Variant | str = Variant.VANE_ONLY,
        action_mode: ActionMode | str = ActionMode.DESIRED_PITCH,
        observation_mode: ObservationMode | str = ObservationMode.CORE,
        episode_horizon_s: float = 10.0,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.num_envs = int(num_envs)
        self.variant = Variant(variant)
        self.action_mode = ActionMode(action_mode)
        self.observation_mode = ObservationMode(observation_mode)
        self.rb_cfg, self.ui_cfg, self.controller_cfg, self.profile = load_baseline_config(self.variant)
        self.timing = EnvironmentTiming(float(self.rb_cfg.dt), float(self.ui_cfg.controller_dt))
        self.scales = ObservationScales()
        self.episode_horizon_s = float(episode_horizon_s)
        self.delay_len = max(0, int(round(self.rb_cfg.servo_delay / self.rb_cfg.dt))) + 1
        self.assist_gain = _gain(self.profile.path)
        self._seed_sequence: np.random.SeedSequence | None = None
        self._rngs: list[np.random.Generator] = []
        self.reset()

    @property
    def moment_limit(self) -> float:
        return float(abs(self.rb_cfg.k_moment) * self.rb_cfg.hover_thrust * self.rb_cfg.vane_angle_max)

    @property
    def braking_accel(self) -> float:
        return float(max(self.controller_cfg.psc_accel_xy_max_mss, 1e-12))

    def _initial_state(self, count: int) -> np.ndarray:
        base = np.array([0.0, self.rb_cfg.target_z, 0.0, 0.0, 0.0, 0.0, self.rb_cfg.hover_thrust, 0.0, 0.0, 0.0, 0.0])
        return np.tile(base, (count, 1)).astype(np.float64)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if seed is not None or not self._rngs:
            self._seed_sequence = np.random.SeedSequence(seed)
            self._rngs = [np.random.default_rng(item) for item in self._seed_sequence.spawn(self.num_envs)]
        options = options or {}
        self.state = self._initial_state(self.num_envs)
        if "state" in options:
            provided = np.asarray(options["state"], dtype=float)
            if provided.shape == (8,) or provided.shape == (11,):
                provided = np.tile(provided, (self.num_envs, 1))
            if provided.shape[0] != self.num_envs or provided.shape[1] not in (8, 11):
                raise ValueError("state must be shape (8,), (11,), (num_envs,8), or (num_envs,11)")
            self.state[:, : provided.shape[1]] = provided
        self.target_x = np.full(self.num_envs, float(options.get("target_x", 1.0)))
        self.target_z = np.full(self.num_envs, float(options.get("target_z", self.rb_cfg.target_z)))
        self.time_s = np.zeros(self.num_envs)
        self.previous_primary = np.zeros(self.num_envs)
        self.previous_allocation = np.zeros(self.num_envs)
        self.last_vane_cmd = np.zeros(self.num_envs)
        self.last_thrust_cmd = np.full(self.num_envs, self.rb_cfg.hover_thrust)
        self.last_q_target = np.zeros(self.num_envs)
        self.delay_queue = np.zeros((self.num_envs, self.delay_len))
        self.rate_integrator = np.zeros(self.num_envs)
        self.rate_last_error = np.zeros(self.num_envs)
        self.last_omega_target = self.state[:, 5].copy()
        self.integrator_inhibited = np.zeros(self.num_envs, dtype=bool)
        self.dwell_s = np.zeros(self.num_envs)
        self.crossing_count = np.zeros(self.num_envs, dtype=np.int64)
        self.crossing_last_sign = np.zeros(self.num_envs, dtype=np.int8)
        self.terminated = np.zeros(self.num_envs, dtype=bool)
        self.truncated = np.zeros(self.num_envs, dtype=bool)
        self.terminal_reason = np.full(self.num_envs, "", dtype=object)
        self.last_flat = {key: np.zeros(self.num_envs) for key in (
            "uncorrected_desired_pitch", "vane_corrected_desired_pitch", "estimated_side_force_angle_beta",
            "reference_force_magnitude", "corrected_thrust_reference", "inverse_residual",
        )}
        self.last_flat["reference_clipped"] = np.zeros(self.num_envs, dtype=bool)
        self.last_flat["reference_singular_or_infeasible"] = np.zeros(self.num_envs, dtype=bool)
        return self._observation(), self._infos([{} for _ in range(self.num_envs)])

    def reset_done(self, mask: np.ndarray, *, options: dict[str, Any] | None = None):
        """Reset only selected rows; other environments and RNG streams are untouched."""
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.num_envs,):
            raise ValueError("mask must have shape (num_envs,)")
        options = options or {}
        ids = np.flatnonzero(mask)
        if not ids.size:
            return self._observation()
        self.state[ids] = self._initial_state(len(ids))
        self.target_x[ids] = float(options.get("target_x", 1.0))
        self.target_z[ids] = float(options.get("target_z", self.rb_cfg.target_z))
        self.time_s[ids] = 0.0
        for array in (self.previous_primary, self.previous_allocation, self.last_vane_cmd, self.last_q_target, self.rate_integrator, self.rate_last_error, self.dwell_s):
            array[ids] = 0.0
        self.last_thrust_cmd[ids] = self.rb_cfg.hover_thrust
        self.last_omega_target[ids] = self.state[ids, 5]
        self.delay_queue[ids] = 0.0
        self.integrator_inhibited[ids] = False
        self.crossing_count[ids] = 0
        self.crossing_last_sign[ids] = 0
        self.terminated[ids] = False
        self.truncated[ids] = False
        self.terminal_reason[ids] = ""
        return self._observation()

    def _flat_reference(self, primary: np.ndarray, desired_az: np.ndarray):
        cfg, cc, state = self.rb_cfg, self.controller_cfg, self.state
        desired_ax = np.clip(primary, -1.0, 1.0) * cc.psc_accel_xy_max_mss
        force_x = cfg.m * desired_ax + cfg.translational_drag * state[:, 3]
        force_z = cfg.m * (desired_az + cfg.g) + cfg.translational_drag * state[:, 4]
        magnitude = np.hypot(force_x, force_z)
        uncorrected = np.where(magnitude > 1e-12, np.arctan2(force_x, force_z), 0.0)
        delta = state[:, 7]
        if cfg.vane_model == "linear_legacy":
            eta, sigma = np.ones(self.num_envs), cfg.k_vane_force * delta
        elif cfg.vane_model == "nonlinear_with_axial_loss":
            eta, sigma = np.clip(1.0 - cfg.k_vane_axial_loss * delta * delta, 0.0, 1.0), cfg.k_vane_side * np.sin(delta)
        else:
            disk_area = np.pi * (0.5 * cfg.duct_diameter) ** 2
            side_k = cfg.vane_lift_slope * cfg.vane_efficiency * cfg.vane_count_effective * cfg.vane_area / max(float(disk_area), 1e-12)
            eta, sigma = np.clip(1.0 - cfg.vane_axial_loss_coefficient * delta * delta, 0.0, 1.0), side_k * np.sin(delta)
        beta = np.arctan2(sigma, eta)
        raw = uncorrected - beta
        limit = min(cc.loit_angle_max, cc.atc_angle_max, cfg.theta_max)
        corrected = np.clip(raw, -limit, limit)
        q = np.hypot(eta, sigma)
        singular = (magnitude <= 1e-12) | (q <= 1e-12)
        thrust = np.divide(magnitude, q, out=np.zeros_like(magnitude), where=~singular)
        infeasible = (thrust > cfg.T_max + 1e-12) | (np.abs(raw) > limit + 1e-12)
        up = np.column_stack([np.sin(corrected), np.cos(corrected)])
        right = np.column_stack([np.cos(corrected), -np.sin(corrected)])
        reconstructed = thrust[:, None] * (eta[:, None] * up + sigma[:, None] * right)
        residual = np.linalg.norm(np.column_stack([force_x, force_z]) - reconstructed, axis=1)
        self.last_flat = {
            "uncorrected_desired_pitch": uncorrected,
            "vane_corrected_desired_pitch": corrected,
            "estimated_side_force_angle_beta": beta,
            "reference_force_magnitude": magnitude,
            "corrected_thrust_reference": thrust,
            "inverse_residual": residual,
            "reference_clipped": infeasible | (corrected != raw),
            "reference_singular_or_infeasible": singular | infeasible,
        }
        return corrected

    def _control_update(self, action: np.ndarray, active: np.ndarray):
        primary, allocation = action[:, 0], action[:, 1]
        desired_az, altitude_thrust = batch_controller.altitude_reference(self.state, self.target_z, self.rb_cfg, self.controller_cfg)
        if self.action_mode is ActionMode.DESIRED_MOMENT:
            desired_moment = np.clip(primary, -1.0, 1.0) * self.moment_limit
            self.last_flat = {key: np.zeros(self.num_envs, dtype=bool if key.startswith("reference_") else float) for key in self.last_flat}
        else:
            if self.action_mode is ActionMode.FLAT_ACCELERATION:
                theta_target = self._flat_reference(primary, desired_az)
            else:
                limit = min(self.controller_cfg.loit_angle_max, self.controller_cfg.atc_angle_max, self.rb_cfg.theta_max)
                theta_target = np.clip(primary, -1.0, 1.0) * limit
                self.last_flat = {key: np.zeros(self.num_envs, dtype=bool if key.startswith("reference_") else float) for key in self.last_flat}
            desired_moment, omega_target, integ, rate_error, _ = batch_controller.attitude_rate_update(
                state=self.state, theta_target=theta_target, last_omega_target=self.last_omega_target,
                integrator=self.rate_integrator, last_error=self.rate_last_error,
                integrator_inhibited=self.integrator_inhibited, cfg=self.rb_cfg, controller=self.controller_cfg,
                dt=self.timing.controller_dt_s, moment_limit=self.moment_limit,
            )
            original_vane, physical, saturated = batch_controller.mixer(desired_moment, self.state[:, 6], self.rb_cfg)
            integ, inhibited = batch_controller.apply_mixer_feedback(
                desired_moment=desired_moment, physical_moment=physical, mixer_saturated=saturated,
                integrator=integ, dt=self.timing.controller_dt_s, integrator_limit=self.controller_cfg.atc_rat_pit_imax,
            )
            self.last_omega_target[active] = omega_target[active]
            self.rate_integrator[active] = integ[active]
            self.rate_last_error[active] = rate_error[active]
            self.integrator_inhibited[active] = inhibited[active]
        ratio = np.zeros(self.num_envs) if self.variant is Variant.VANE_ONLY else 0.5 * (np.clip(allocation, -1.0, 1.0) + 1.0)
        mm = self.rb_cfg.moving_mass
        authority = np.maximum(0.0, self.state[:, 6]) * mm.mass_kg / self.rb_cfg.m
        requested = ratio * desired_moment
        q_target = np.zeros(self.num_envs)
        nonzero = (ratio > 0.0) & (authority > 1e-12)
        q_target[nonzero] = np.clip(requested[nonzero] / authority[nonzero], -mm.max_offset_m, mm.max_offset_m)
        current_mass = authority * self.state[:, 8]
        vane_cmd, _, _ = batch_controller.mixer(desired_moment - current_mass, self.state[:, 6], self.rb_cfg)
        self.last_thrust_cmd[active] = altitude_thrust[active]
        self.last_vane_cmd[active] = vane_cmd[active]
        self.last_q_target[active] = q_target[active]

    def _tracker_and_termination(self, active: np.ndarray):
        error = self.target_x - self.state[:, 0]
        in_band = (np.abs(error) <= STRICT_POSITION_BAND_M) & (np.abs(self.state[:, 3]) <= STRICT_VELOCITY_BAND_M_S)
        self.dwell_s[active] = np.where(in_band[active], self.dwell_s[active] + self.rb_cfg.dt, 0.0)
        outside = np.abs(error) > 0.01
        signs = np.where(error > 0.0, 1, -1).astype(np.int8)
        crossing = active & outside & (self.crossing_last_sign != 0) & (signs != self.crossing_last_sign)
        self.crossing_count[crossing] += 1
        update_sign = active & outside
        self.crossing_last_sign[update_sign] = signs[update_sign]
        reasons = batch_dynamics_numpy.safety_reasons(self.state, self.rb_cfg)
        pitch = (reasons == "") & (np.abs(self.state[:, 2]) >= math.radians(85.0))
        reasons[pitch] = "pitch divergence"
        second = (reasons == "") & (self.crossing_count >= 2)
        reasons[second] = "second meaningful crossing"
        new_failure = active & (reasons != "")
        self.terminal_reason[new_failure] = reasons[new_failure]
        self.terminated[new_failure] = True
        success = active & ~new_failure & (self.dwell_s + 1e-12 >= STRICT_DWELL_S)
        self.terminal_reason[success] = "strict settling dwell"
        self.terminated[success] = True
        return error, success, new_failure

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.num_envs, 2):
            raise ValueError("action must have shape (num_envs, 2)")
        action = np.clip(action, -1.0, 1.0)
        active_start = ~(self.terminated | self.truncated)
        previous_error = self.target_x - self.state[:, 0]
        success = np.zeros(self.num_envs, dtype=bool)
        failure = np.zeros(self.num_envs, dtype=bool)
        for physics_index in range(self.timing.physics_steps_per_policy):
            active = ~(self.terminated | self.truncated)
            if not np.any(active):
                break
            if physics_index % self.timing.physics_steps_per_controller == 0:
                self._control_update(action, active)
            tdot = batch_actuators.motor_update(self.state[:, 6], self.last_thrust_cmd, self.rb_cfg.T_max, self.rb_cfg.motor_time_constant)
            vdot, _, _ = batch_actuators.servo_update(
                vane_angle=self.state[:, 7], vane_command=self.last_vane_cmd, delay_queue=self.delay_queue,
                angle_limit=self.rb_cfg.vane_angle_max, rate_limit=self.rb_cfg.vane_rate_limit,
                tau=self.rb_cfg.servo_time_constant, deadband=self.rb_cfg.servo_deadband,
            )
            next_state, _ = batch_dynamics_numpy.step(self.state, tdot, vdot, self.last_q_target, self.rb_cfg)
            self.state[active] = next_state[active]
            self.time_s[active] += self.rb_cfg.dt
            _, success_now, failure_now = self._tracker_and_termination(active)
            success |= success_now
            failure |= failure_now
        timeout = active_start & ~self.terminated & (self.time_s + 1e-12 >= self.episode_horizon_s)
        self.truncated[timeout] = True
        error = self.target_x - self.state[:, 0]
        direction = np.where(error >= 0.0, 1.0, -1.0)
        toward = np.maximum(0.0, direction * self.state[:, 3])
        margin = np.abs(error) - toward * toward / (2.0 * self.braking_accel)
        far = np.abs(error) > 0.20
        cfg = RewardConfig()
        components = {
            "r_time": np.where(active_start, -cfg.time_cost_per_s * self.timing.policy_dt_s, 0.0),
            "r_progress": np.where(active_start, cfg.progress_weight * (np.abs(previous_error) - np.abs(error)), 0.0),
            "r_velocity_far": np.where(active_start & far & (margin > 0.0), cfg.far_velocity_weight * np.maximum(0.0, direction * self.state[:, 3]), 0.0),
            "r_braking": np.where(active_start & (margin <= 0.0), cfg.braking_weight * np.maximum(0.0, -direction * self.state[:, 3]), 0.0),
            "r_near_target_settle": np.where(active_start & ~far, -cfg.near_settle_weight * (error * error + self.state[:, 3] ** 2 + 0.15 * self.state[:, 2] ** 2 + 0.03 * self.state[:, 5] ** 2), 0.0),
            "r_crossing": np.where(active_start & (self.crossing_count >= 2), -cfg.second_crossing_penalty, 0.0),
            "r_terminal": np.where(success, cfg.success_bonus, np.where(failure, -cfg.failure_penalty, 0.0)),
        }
        reward = sum(components.values())
        self.previous_primary[active_start] = action[active_start, 0]
        self.previous_allocation[active_start] = action[active_start, 1]
        component_rows = [{key: float(values[i]) for key, values in components.items()} for i in range(self.num_envs)]
        return self._observation(), reward.astype(np.float64), self.terminated.copy(), self.truncated.copy(), self._infos(component_rows)

    def _observation(self):
        s, cfg, mm = self.state, self.rb_cfg, self.rb_cfg.moving_mass
        error = self.target_x - s[:, 0]
        direction = np.where(error >= 0.0, 1.0, -1.0)
        toward = np.maximum(0.0, direction * s[:, 3])
        margin = np.abs(error) - toward * toward / (2.0 * self.braking_accel)
        core = np.column_stack([
            np.clip(error / self.scales.horizontal_error_m, -1.0, 1.0),
            np.clip(s[:, 3] / self.scales.horizontal_velocity_m_s, -1.0, 1.0),
            np.clip((self.target_z - s[:, 1]) / self.scales.altitude_error_m, -1.0, 1.0),
            np.clip(s[:, 4] / self.scales.vertical_velocity_m_s, -1.0, 1.0),
            np.clip(s[:, 2] / cfg.theta_max, -1.0, 1.0),
            np.clip(s[:, 5] / cfg.omega_target_max, -1.0, 1.0),
            np.clip(s[:, 6] / cfg.T_max, -1.0, 1.0),
            np.clip(s[:, 7] / cfg.vane_angle_max, -1.0, 1.0),
            np.clip(s[:, 8] / mm.max_offset_m, -1.0, 1.0),
            np.clip(s[:, 9] / mm.max_rate_m_s, -1.0, 1.0),
            np.clip(s[:, 10] / mm.max_offset_m, -1.0, 1.0),
            self.previous_primary,
            self.previous_allocation,
            np.clip(margin / self.scales.braking_margin_m, -1.0, 1.0),
        ]).astype(np.float32)
        if self.observation_mode is ObservationMode.CORE:
            return core
        extra = np.column_stack([
            np.clip(self.rate_integrator / 0.15, -1.0, 1.0),
            np.clip(self.rate_last_error / cfg.omega_target_max, -1.0, 1.0),
            np.clip(self.last_omega_target / cfg.omega_target_max, -1.0, 1.0),
            self.integrator_inhibited.astype(np.float32),
            np.clip(self.delay_queue / cfg.vane_angle_max, -1.0, 1.0),
        ]).astype(np.float32)
        return np.concatenate([core, extra], axis=1)

    def _infos(self, component_rows):
        info = []
        for i in range(self.num_envs):
            flat = {key: (bool(value[i]) if value.dtype == bool else float(value[i])) for key, value in self.last_flat.items()}
            info.append({
                "time_s": float(self.time_s[i]), "target_x": float(self.target_x[i]), "target_z": float(self.target_z[i]),
                "terminal_reason": str(self.terminal_reason[i]), "strict_dwell_s": float(self.dwell_s[i]),
                "meaningful_crossing_count": int(self.crossing_count[i]), "flat_reference": flat,
                "reward_components": component_rows[i],
            })
        return info

    @property
    def internal_state_full(self):
        return {
            "physical_state": self.state.copy(), "rate_pid_integrator": self.rate_integrator.copy(),
            "rate_pid_last_error": self.rate_last_error.copy(), "last_omega_target": self.last_omega_target.copy(),
            "servo_delay_queue": self.delay_queue.copy(), "settling_dwell_s": self.dwell_s.copy(),
            "crossing_count": self.crossing_count.copy(), "crossing_last_sign": self.crossing_last_sign.copy(),
            "terminal_reason": self.terminal_reason.copy(),
        }
