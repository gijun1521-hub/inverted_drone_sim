# RL foundation: scope and acceptance criteria

Included in this change:

- profile hash lock and PR #25 `+1 m` strict-settling baseline test;
- scalar deterministic environment for the three action contracts;
- full-state/core/debug observation separation;
- flatness-inspired / inverse-dynamics-guided acceleration-reference telemetry;
- deterministic NumPy batch environment, reset/partial-reset behavior, and
  scalar-to-batch parity;
- strict-settling and terminal diagnostics, reward component contract, and
  batch-size benchmark at 32, 128, 512, and 1024 environments.

Deferred to later PRs:

- PPO training and hyperparameter optimization;
- compact-observation ablation;
- benchmark optimization beyond the reference NumPy implementation;
- any physics/controller/profile change or a claim of exact differential
  flatness for the full simulator.

Acceptance requires clean baseline hashes and result files, exact scalar/batch
parity for matching rows, deterministic reset and partial reset, strict
settling agreement within one physics timestep, focused RL tests, the existing
full test suite, simulation validation, profile/hash verification, public
hygiene, and the specified benchmark sizes.
