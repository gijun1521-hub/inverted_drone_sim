# Flatness scope and acceleration-reference rationale

## Terms used here

- **Idealized Vane-only PVTOL reduction:** shifted-position local flatness
  candidate.
- **Current full simulator:** exact differential flatness not established.
- **RL adapter:** flatness-inspired / inverse-dynamics-guided.

The final two statements apply equally to Moving-mass-assist. This package does
not claim the production simulator is exactly differentially flat.

## Why `[x, z]` is not an established full-model flat output

For thrust `T`, pitch `theta`, and vane command `delta`, write the body-up and
body-right directions as `b_u = [sin(theta), cos(theta)]` and
`b_r = [cos(theta), -sin(theta)]`. The ideal Vane-only force is
`F = T * (eta(delta) * b_u + sigma(delta) * b_r)`.

It has a side-force angle `beta(delta) = atan2(sigma, eta)`. Thus
translational acceleration constrains `theta + beta`, rather than `theta` and
`delta` separately. Vane side force also creates pitch moment, so the usual
planar quadrotor inversion (force direction determines attitude, then an
independent torque determines attitude dynamics) does not apply. A shifted
position using a small geometry offset may be locally invertible in a
simplified, direct-actuator PVTOL reduction, but the candidate is local and
singularity-dependent.

## Dynamic extension and moving mass

Motor lag, servo pure delay, deadband, servo lag, and rate limiting add actuator
states and constraints. An exact treatment would need dynamic extension and
would still be piecewise because of saturation and switching. The moving mass
adds position, velocity, target, travel limits, and an independent moment path;
this introduces additional inverse-map non-uniqueness. The current model also
has drag, damping, nonlinear force curves, allocation limits, and safety logic.

Consequently exact reconstruction fails or becomes non-unique near zero force,
side-force-angle singularities, saturation, rate limits, delay transitions, and
moving-mass allocation ambiguity.

## Implemented first-step adapter

The policy supplies only desired horizontal acceleration. The existing altitude
controller supplies the vertical acceleration/reference and remains the
authoritative thrust controller. From the desired net force direction, the
adapter calculates an uncorrected pitch, uses the measured vane angle to compute
`beta`, and emits a vane-corrected pitch to the existing attitude and Rate PID
path. Corrected thrust is calculated solely as telemetry. The scalar and NumPy
batch implementations use the same equations and are tested for parity.

Later work may study compact-observation ablations, dynamic-extension reference
models, and PPO training/tuning. None is part of this foundation.
