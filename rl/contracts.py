"""Explicit contracts shared by scalar and NumPy RL environments."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Variant(str, Enum):
    VANE_ONLY = "vane_only"
    MOVING_MASS_ASSIST = "moving_mass_assist"


class ActionMode(str, Enum):
    """Primary action semantics; every mode also receives an allocation action."""

    FLAT_ACCELERATION = "flat_acceleration"
    DESIRED_PITCH = "desired_pitch"
    DESIRED_MOMENT = "desired_moment"


class ObservationMode(str, Enum):
    CORE = "policy_observation_core"
    MARKOV_DEBUG = "policy_observation_markov_debug"


@dataclass(frozen=True)
class EnvironmentTiming:
    physics_dt_s: float
    controller_dt_s: float
    policy_dt_s: float = 0.02

    def __post_init__(self) -> None:
        physics_per_controller = self.controller_dt_s / self.physics_dt_s
        physics_per_policy = self.policy_dt_s / self.physics_dt_s
        if round(physics_per_controller) != physics_per_controller:
            raise ValueError("controller_dt_s must be an integral number of physics steps")
        if round(physics_per_policy) != physics_per_policy:
            raise ValueError("policy_dt_s must be an integral number of physics steps")

    @property
    def physics_steps_per_controller(self) -> int:
        return int(round(self.controller_dt_s / self.physics_dt_s))

    @property
    def physics_steps_per_policy(self) -> int:
        return int(round(self.policy_dt_s / self.physics_dt_s))


@dataclass(frozen=True)
class ObservationScales:
    """Fixed, documented scales. They are not learned running statistics."""

    horizontal_error_m: float = 3.0
    horizontal_velocity_m_s: float = 3.5
    altitude_error_m: float = 1.0
    vertical_velocity_m_s: float = 1.0
    braking_margin_m: float = 3.0


CORE_OBSERVATION_FIELDS = (
    "horizontal_position_error",
    "horizontal_velocity",
    "altitude_error",
    "vertical_velocity",
    "pitch",
    "pitch_rate",
    "thrust",
    "vane_angle",
    "moving_mass_position",
    "moving_mass_velocity",
    "moving_mass_target",
    "previous_primary_action",
    "previous_allocation_action",
    "braking_margin",
)


MARKOV_DEBUG_EXTRA_FIELDS = (
    "rate_pid_integrator",
    "rate_pid_last_error",
    "last_omega_target",
    "rate_pid_integrator_inhibited",
    "servo_delay_queue",
)
