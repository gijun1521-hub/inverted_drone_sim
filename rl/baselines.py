"""Immutable PR #25 baseline provenance and profile loading."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

try:
    from ..params import load_interactive_config
except ImportError:  # pragma: no cover - direct execution from repository root
    from params import load_interactive_config

from .contracts import Variant


REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = REPO_ROOT / "results" / "analysis" / "variant_controller_optimization" / "profiles"
PR25_MERGE_COMMIT = "95b94e69c3169ee8f93be1f7f88b0e4bc5a1fa73"
PR26_MAIN_COMMIT = "73e24bf6e3d43880056d244d32ae65b154d07e8f"
EXPECTED_PROFILE_HASHES = {
    Variant.VANE_ONLY: "ddbfe044be85cacd137465893ac9f6f058a4340526d58f45365411817b617ef3",
    Variant.MOVING_MASS_ASSIST: "91cc400bf3dd9e07e56a714b403f4364fb1d1f246cdae8c5cbae0d741bfb93c0",
}
STRICT_SETTLING_REFERENCE_S = {
    Variant.VANE_ONLY: 7.900,
    Variant.MOVING_MASS_ASSIST: 7.560,
}


@dataclass(frozen=True)
class BaselineProfile:
    variant: Variant
    path: Path
    sha256: str


def profile_path(variant: Variant | str) -> Path:
    variant = Variant(variant)
    return PROFILE_DIR / f"{variant.value}.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def baseline_profile(variant: Variant | str) -> BaselineProfile:
    variant = Variant(variant)
    path = profile_path(variant)
    actual = sha256_file(path)
    expected = EXPECTED_PROFILE_HASHES[variant]
    if actual != expected:
        raise RuntimeError(
            f"PR #25 profile hash changed for {variant.value}: {actual}, expected {expected}"
        )
    return BaselineProfile(variant=variant, path=path, sha256=actual)


def load_baseline_config(variant: Variant | str):
    """Return committed config objects without rewriting profile data."""
    profile = baseline_profile(variant)
    return (*load_interactive_config(profile.path), profile)
