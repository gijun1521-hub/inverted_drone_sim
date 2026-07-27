# RL environment contract

This package is a deterministic RL-facing adapter around the committed
single-fan simulator. It does not alter simulator physics, profiles,
controllers, actuators, or legacy root environments.

## Baseline lock

Both `vane_only` and `moving_mass_assist` load their PR #25 profile directly
from `profiles/controller_optimization/`. Their SHA-256 hashes are asserted
before construction. The reference `+1 m` strict-settling results are 7.900 s
and 7.560 s respectively, with one physics timestep (0.005 s) tolerance in the
baseline test.

The Vane-only environment deliberately retains the committed eleven-element
plant state and moving-mass geometry. It only commands a zero moving-mass
target; it does not reduce the physics model to an eight-state model.

## Actions

All environments accept a deterministic two-scalar action. The first element
is the primary action and the second is the allocation action.

| Mode | Primary action | Path |
| --- | --- | --- |
| `flat_acceleration` | desired horizontal acceleration | flatness-inspired / inverse-dynamics-guided acceleration reference → existing attitude controller → existing Rate PID → allocator → actuators → plant |
| `desired_pitch` | desired pitch | existing attitude controller → existing Rate PID → allocator → actuators → plant |
| `desired_moment` | desired total pitch moment | allocator → actuators → plant; it bypasses the Rate PID |

For `flat_acceleration`, the existing altitude controller remains the
authoritative source of thrust on the default path. Corrected thrust is
telemetry only. The adapter records uncorrected and vane-corrected desired
pitch, the estimated side-force angle `beta`, reference force magnitude,
corrected-thrust estimate, inverse residual, and clipped/singular flags.

## State and observations

`internal_state_full` is diagnostic state. It includes physical and
moving-mass state, PID memory, last omega target, servo delay queue, scheduler
phase, strict-settling dwell, crossing tracking, and limiter state.

The default `policy_observation_core` is exactly:

1. horizontal position error
2. horizontal velocity
3. altitude error
4. vertical velocity
5. pitch
6. pitch rate
7. thrust
8. vane angle
9. moving-mass position
10. moving-mass velocity
11. moving-mass target
12. previous primary action
13. previous allocation action
14. braking margin

`policy_observation_markov_debug` appends PID memory and the servo-delay queue
to the core vector for parity and future ablations. Neither observation mode
contains settling dwell, crossing count, terminal bookkeeping, or reward
accumulation.

## Time, termination, and reward

The default timing is a 0.005 s physics timestep, a 0.010 s controller tick,
and a 0.020 s policy step. Every policy step preserves this order:

1. controller scheduling
2. motor dynamics
3. servo delay, deadband, lag, and rate limiting
4. moving-mass target update
5. moving-mass limits
6. force and moment calculation
7. semi-implicit integration
8. safety and termination checks

Strict settling is the exact PR #25 detector: position error at most 0.025 m,
horizontal speed at most 0.03 m/s, continuously for at least 0.75 s, with a
later escape rejecting an earlier quiet interval. Its online dwell and crossing
values are diagnostics, not policy inputs.

The reward exposes stable component names: `r_time`, `r_progress`,
`r_velocity_far`, `r_braking`, `r_near_target_settle`, `r_crossing`, and
`r_terminal`. A ranking test fixes the intended ordering from successful
settling through progress, overshoot, and failure.
