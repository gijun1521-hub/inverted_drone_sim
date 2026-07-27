"""RL environment foundations for the deterministic 2D single-fan simulator.

This package deliberately leaves the established simulator modules untouched.
"""

from .contracts import ActionMode, ObservationMode, Variant
from .env import SingleFanRLEnv
from .vector_env import NumpySingleFanVectorEnv

__all__ = [
    "ActionMode",
    "ObservationMode",
    "Variant",
    "SingleFanRLEnv",
    "NumpySingleFanVectorEnv",
]
