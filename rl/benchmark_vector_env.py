"""Benchmark the NumPy forward backend without PPO training or output files."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np

from .contracts import ActionMode, Variant
from .vector_env import NumpySingleFanVectorEnv


def _array_bytes(env: NumpySingleFanVectorEnv) -> int:
    return int(sum(value.nbytes for value in env.internal_state_full.values() if isinstance(value, np.ndarray)))


def benchmark(env_count: int, *, steps: int, repeats: int, variant: Variant, action_mode: ActionMode) -> dict:
    durations = []
    array_bytes = 0
    for _ in range(repeats):
        env = NumpySingleFanVectorEnv(env_count, variant=variant, action_mode=action_mode)
        env.reset(seed=20260727)
        actions = np.zeros((env_count, 2), dtype=np.float64)
        env.step(actions)  # warm-up allocation and imports
        started = perf_counter()
        for _ in range(steps):
            env.step(actions)
        durations.append(perf_counter() - started)
        array_bytes = _array_bytes(env)
    median_s = float(np.median(durations))
    transitions = env_count * steps
    physics_steps = transitions * env.timing.physics_steps_per_policy
    return {
        "envs": env_count,
        "policy_steps": steps,
        "repeats": repeats,
        "median_wall_time_s": median_s,
        "transitions_per_s": transitions / max(median_s, 1e-12),
        "physics_steps_per_s": physics_steps / max(median_s, 1e-12),
        "backend_array_bytes": array_bytes,
        "variant": variant.value,
        "action_mode": action_mode.value,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark deterministic NumPy RL environment rollouts.")
    parser.add_argument("--envs", type=int, nargs="+", default=[32, 128, 512, 1024])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--variant", choices=[item.value for item in Variant], default=Variant.VANE_ONLY.value)
    parser.add_argument("--action-mode", choices=[item.value for item in ActionMode], default=ActionMode.DESIRED_PITCH.value)
    args = parser.parse_args(argv)
    report = [
        benchmark(count, steps=args.steps, repeats=args.repeats, variant=Variant(args.variant), action_mode=ActionMode(args.action_mode))
        for count in args.envs
    ]
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
