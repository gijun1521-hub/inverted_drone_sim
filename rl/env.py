"""Scalar Gymnasium reference environment built on the existing simulator objects."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise ImportError("Gymnasium is required for rl.env") from exc

try:
    from ..actuators import FirstOrderMotor, VaneServo
    from ..cascaded_controller import AttitudeController, RatePIDController
    from ..config import ControllerConfig, RigidBodyConfig
    from ..rigid_body_model import RigidBodySingleFan2D
    from ..singlecopter_mixer import SingleCopterMixer
except ImportError:  # pragma: no cover
    from actuators import FirstOrderMotor, VaneServo
    from cascaded_controller import AttitudeController, RatePIDController
    from config import ControllerConfig, RigidBodyConfig
    from rigid_body_model import RigidBodySingleFan2D
    from singlecopter_mixer import SingleCopterMixer

from .baselines import load_baseline_config
from .contracts import ActionMode, EnvironmentTiming, ObservationMode, ObservationScales, Variant
from .flatness_reference import FlatAccelerationReference, acceleration_reference
from .observations import braking_margin, observation
from .reward_spec import reward_components, total_reward
from .termination import OnlineTrackers, terminal_reason


def _profile_assist_gain(path: Path) -> float:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return float(raw["analysis"]["variant_controller_optimization"]["selected_candidate"]["moving_mass_assist_gain_m_per_Nm"])


def _empty_flat_reference() -> FlatAccelerationReference:
    return FlatAccelerationReference(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False)


class SingleFanRLEnv(gym.Env):
    """Reference scalar environment; it does not alter simulator source modules.

    `flat_acceleration` is a flatness-inspired / inverse-dynamics-guided
    acceleration reference. The full simulator is not claimed to be exactly
    differentially flat.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        variant: Variant | str = Variant.VANE_ONLY,
        action_mode: ActionMode | str = ActionMode.DESIRED_PITCH,
        observation_mode: ObservationMode | str = ObservationMode.CORE,
        episode_horizon_s: float = 10.0,
    ) -> None:
        super().__init__()
        self.variant = Variant(variant)
        self.action_mode = ActionMode(action_mode)
        self.observation_mode = ObservationMode(observation_mode)
        self.rb_cfg, self.ui_cfg, self.controller_cfg, self.profile = load_baseline_config(self.variant)
        self.timing = EnvironmentTiming(
            physics_dt_s=float(self.rb_cfg.dt), controller_dt_s=float(self.ui_cfg.controller_dt)
        )
        self.scales = ObservationScales()
        self.episode_horizon_s = float(episode_horizon_s)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        delay_len = max(0, int(round(self.rb_cfg.servo_delay / self.rb_cfg.dt))) + 1
        observation_dim = 14 if self.observation_mode is ObservationMode.CORE else 14 + 4 + delay_len
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(observation_dim,), dtype=np.float32)
        self.plant: RigidBodySingleFan2D
        self.motor: FirstOrderMotor
        self.servo: VaneServo
        self.attitude: AttitudeController
        self.rate: RatePIDController
        self.mixer: SingleCopterMixer
        self.trackers = OnlineTrackers()
        self.time_s = 0.0
        self.target_x = 1.0
        self.target_z = float(self.rb_cfg.target_z)
        self.previous_primary_action = 0.0
        self.previous_allocation_action = 0.0
        self.last_vane_cmd = 0.0
        self.last_thrust_cmd = float(self.rb_cfg.hover_thrust)
        self.last_moving_mass_target = 0.0
        self.last_flat_reference = _empty_flat_reference()
        self._times: list[float] = []
        self._errors: list[float] = []
        self._velocities: list[float] = []
        self._terminated_reason = ""
        self.assist_gain = _profile_assist_gain(self.profile.path)

    @property
    def moment_limit(self) -> float:
        return float(abs(self.rb_cfg.k_moment) * self.rb_cfg.hover_thrust * self.rb_cfg.vane_angle_max)

    @property
    def braking_accel(self) -> float:
        return float(max(self.controller_cfg.psc_accel_xy_max_mss, 1e-12))

    def _build_runtime(self) -> None:
        self.plant = RigidBodySingleFan2D(self.rb_cfg)
        self.motor = FirstOrderMotor(self.rb_cfg.T_max, self.rb_cfg.motor_time_constant)
        self.servo = VaneServo(
            dt=self.rb_cfg.dt,
            angle_limit=self.rb_cfg.vane_angle_max,
            rate_limit=self.rb_cfg.vane_rate_limit,
            time_constant=self.rb_cfg.servo_time_constant,
            deadband=self.rb_cfg.servo_deadband,
            command_delay=self.rb_cfg.servo_delay,
        )
        self.attitude = AttitudeController(self.rb_cfg, kp_theta=self.controller_cfg.atc_ang_pit_p)
        self.rate = RatePIDController(
            moment_limit=self.moment_limit,
            kp=self.controller_cfg.atc_rat_pit_p,
            ki=self.controller_cfg.atc_rat_pit_i,
            kd=self.controller_cfg.atc_rat_pit_d,
            kff=self.controller_cfg.atc_rat_pit_ff,
            integrator_limit=self.controller_cfg.atc_rat_pit_imax,
        )
        self.mixer = SingleCopterMixer(
            self.rb_cfg.k_moment, self.rb_cfg.vane_angle_max, self.rb_cfg.thrust_control_floor
        )

    def _default_state(self) -> np.ndarray:
        return np.array(
            [0.0, self.target_z, 0.0, 0.0, 0.0, 0.0, self.rb_cfg.hover_thrust, 0.0], dtype=float
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        options = options or {}
        self.target_x = float(options.get("target_x", 1.0))
        self.target_z = float(options.get("target_z", self.rb_cfg.target_z))
        self._build_runtime()
        state = np.asarray(options.get("state", self._default_state()), dtype=float)
        self.plant.reset(state)
        self.servo.reset()
        self.attitude.reset_to_current(float(self.plant.state[2]), float(self.plant.state[5]))
        self.rate.reset(initial_error=-float(self.plant.state[5]))
        self.time_s = 0.0
        self.previous_primary_action = 0.0
        self.previous_allocation_action = 0.0
        self.last_vane_cmd = 0.0
        self.last_thrust_cmd = float(self.rb_cfg.hover_thrust)
        self.last_moving_mass_target = 0.0
        self.last_flat_reference = _empty_flat_reference()
        self.trackers.reset()
        self._times, self._errors, self._velocities = [], [], []
        self._terminated_reason = ""
        return self._observation(), self._info(reward_components=None)

    def _altitude_reference(self, state: np.ndarray) -> tuple[float, float]:
        """Matches the zero-stick ALT_HOLD vertical section of ManualControlSystem."""
        z, theta, vz = float(state[1]), float(state[2]), float(state[4])
        desired_vz = float(
            np.clip(
                self.controller_cfg.psc_posz_p * (self.target_z - z),
                -self.controller_cfg.pilot_speed_dn_ms,
                self.controller_cfg.pilot_speed_up_ms,
            )
        )
        desired_az = float(
            np.clip(
                self.controller_cfg.psc_velz_p * (desired_vz - vz),
                -self.controller_cfg.pilot_accel_z_mss,
                self.controller_cfg.pilot_accel_z_mss,
            )
        )
        thrust_cmd = self.rb_cfg.m * (self.rb_cfg.g + desired_az) / max(0.2, math.cos(theta))
        return desired_az, float(np.clip(thrust_cmd, 0.0, self.rb_cfg.T_max))

    def _allocation(self, desired_moment: float, allocation_action: float, state: np.ndarray) -> tuple[float, float, float]:
        ratio = 0.0 if self.variant is Variant.VANE_ONLY else 0.5 * (float(np.clip(allocation_action, -1.0, 1.0)) + 1.0)
        mm = self.rb_cfg.moving_mass
        q = float(state[8]) if state.size > 8 else 0.0
        thrust = max(0.0, float(state[6]))
        mass_authority = thrust * mm.mass_kg / self.rb_cfg.m
        requested_mass_moment = ratio * desired_moment
        if ratio <= 0.0 or mass_authority <= 1e-12:
            q_target = 0.0
        else:
            q_target = float(np.clip(requested_mass_moment / mass_authority, -mm.max_offset_m, mm.max_offset_m))
        current_mass_moment = mass_authority * q
        vane_request = desired_moment - current_mass_moment
        mixed = self.mixer.mix(vane_request, thrust)
        return mixed.vane_angle_cmd, q_target, ratio

    def _controller_update(self, action: np.ndarray) -> None:
        state = self.plant.state
        primary, allocation = float(action[0]), float(action[1])
        desired_az, altitude_thrust = self._altitude_reference(state)
        if self.action_mode is ActionMode.DESIRED_MOMENT:
            desired_moment = float(np.clip(primary, -1.0, 1.0) * self.moment_limit)
            theta_target = float(state[2])
            self.last_flat_reference = _empty_flat_reference()
        else:
            if self.action_mode is ActionMode.FLAT_ACCELERATION:
                desired_ax = float(np.clip(primary, -1.0, 1.0) * self.controller_cfg.psc_accel_xy_max_mss)
                self.last_flat_reference = acceleration_reference(
                    cfg=self.rb_cfg,
                    controller_cfg=self.controller_cfg,
                    state=state,
                    desired_horizontal_acceleration=desired_ax,
                    desired_vertical_acceleration=desired_az,
                )
                theta_target = self.last_flat_reference.vane_corrected_desired_pitch
            else:
                theta_limit = min(
                    self.controller_cfg.loit_angle_max, self.controller_cfg.atc_angle_max, self.rb_cfg.theta_max
                )
                theta_target = float(np.clip(primary, -1.0, 1.0) * theta_limit)
                self.last_flat_reference = _empty_flat_reference()
            omega_target = self.attitude.compute(float(state[2]), theta_target, self.timing.controller_dt_s)
            desired_moment, *_ = self.rate.compute(omega_target, float(state[5]), self.timing.controller_dt_s)
        vane_cmd, q_target, _ratio = self._allocation(desired_moment, allocation, state)
        mixer_feedback = self.mixer.mix(desired_moment, float(state[6]))
        if self.action_mode is not ActionMode.DESIRED_MOMENT:
            self.rate.apply_mixer_feedback(desired_moment, mixer_feedback, self.timing.controller_dt_s)
        self.last_vane_cmd = float(vane_cmd)
        self.last_thrust_cmd = float(altitude_thrust)
        self.last_moving_mass_target = float(q_target)

    def _physics_step(self) -> str:
        state = self.plant.state
        motor = self.motor.update(float(state[6]), self.last_thrust_cmd)
        servo = self.servo.update(float(state[7]), self.last_vane_cmd)
        self.plant.step(
            motor.thrust_dot,
            servo.vane_angle_dot,
            moving_mass_target_m=self.last_moving_mass_target,
        )
        self.time_s += self.rb_cfg.dt
        error = self.target_x - float(self.plant.state[0])
        self.trackers.update(error, float(self.plant.state[3]), self.rb_cfg.dt)
        self._times.append(self.time_s)
        self._errors.append(error)
        self._velocities.append(float(self.plant.state[3]))
        return terminal_reason(state=self.plant.state, cfg=self.rb_cfg, trackers=self.trackers)

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,):
            raise ValueError("action must have shape (2,)")
        action = np.clip(action, -1.0, 1.0)
        previous_error = self.target_x - float(self.plant.state[0])
        reason = ""
        for physics_index in range(self.timing.physics_steps_per_policy):
            if physics_index % self.timing.physics_steps_per_controller == 0:
                self._controller_update(action)
            reason = self._physics_step()
            if reason:
                break
        success = not reason and self.trackers.dwell_s + 1e-12 >= 0.75
        if success:
            reason = "strict settling dwell"
        truncated = not reason and self.time_s + 1e-12 >= self.episode_horizon_s
        error = self.target_x - float(self.plant.state[0])
        margin = braking_margin(self.target_x, float(self.plant.state[0]), float(self.plant.state[3]), self.braking_accel)
        components = reward_components(
            previous_error=previous_error,
            error=error,
            vx=float(self.plant.state[3]),
            theta=float(self.plant.state[2]),
            omega=float(self.plant.state[5]),
            braking_margin_m=margin,
            dt=min(self.timing.policy_dt_s, self.episode_horizon_s),
            crossing_count=self.trackers.crossing_count,
            success=success,
            failure=bool(reason and not success),
        )
        self.previous_primary_action = float(action[0])
        self.previous_allocation_action = float(action[1])
        self._terminated_reason = reason
        return self._observation(), total_reward(components), bool(reason), bool(truncated), self._info(components)

    def _observation(self) -> np.ndarray:
        return observation(
            self.observation_mode,
            state=self.plant.state,
            target_x=self.target_x,
            target_z=self.target_z,
            previous_primary_action=self.previous_primary_action,
            previous_allocation_action=self.previous_allocation_action,
            cfg=self.rb_cfg,
            scales=self.scales,
            braking_accel=self.braking_accel,
            rate_integrator=self.rate.integrator,
            rate_last_error=self.rate._last_error,
            last_omega_target=self.attitude._last_omega_target,
            integrator_inhibited=self.rate.last_integrator_inhibited,
            servo_delay_queue=np.asarray(self.servo._commands, dtype=float),
        )

    def _info(self, reward_components: dict[str, float] | None) -> dict[str, Any]:
        flat = asdict(self.last_flat_reference)
        return {
            "time_s": self.time_s,
            "target_x": self.target_x,
            "target_z": self.target_z,
            "terminal_reason": self._terminated_reason,
            "strict_dwell_s": self.trackers.dwell_s,
            "meaningful_crossing_count": self.trackers.crossing_count,
            "flat_reference": flat,
            "reward_components": reward_components or {},
        }

    @property
    def internal_state_full(self) -> dict[str, Any]:
        """Diagnostic state; deliberately not the default PPO observation."""
        return {
            "physical_state": self.plant.state.copy(),
            "rate_pid_integrator": self.rate.integrator,
            "rate_pid_last_error": self.rate._last_error,
            "last_omega_target": self.attitude._last_omega_target,
            "servo_delay_queue": np.asarray(self.servo._commands, dtype=float).copy(),
            "scheduler_phase": int(round(self.time_s / self.rb_cfg.dt)) % self.timing.physics_steps_per_controller,
            "settling_dwell_s": self.trackers.dwell_s,
            "crossing_count": self.trackers.crossing_count,
            "crossing_last_sign": self.trackers.last_non_deadband_sign,
            "last_moving_mass_target": self.last_moving_mass_target,
        }

    def strict_settling_history(self):
        from .termination import strict_settling_from_history

        return strict_settling_from_history(self._times, self._errors, self._velocities, event_time_s=0.0)
