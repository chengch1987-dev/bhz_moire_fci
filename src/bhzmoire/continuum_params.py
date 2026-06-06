"""Continuum BHZ parameter presets.

The presets in this module are labels for reproducible scans. Placeholder
presets are code-validation values only. Literature/material presets should be
added only when their source and unit conversion are documented.
"""

from __future__ import annotations

from dataclasses import dataclass

from bhzmoire.continuum_bhz import ContinuumBHZParams


@dataclass(frozen=True)
class ContinuumBHZPreset:
    """Named continuum BHZ parameter set with provenance metadata."""

    name: str
    params: ContinuumBHZParams
    label: str
    source: str
    is_placeholder: bool
    notes: str


PLACEHOLDER_VALIDATION_PRESET = ContinuumBHZPreset(
    name="placeholder_validation",
    params=ContinuumBHZParams(A=365.0, B=700.0, D=50.0, M=-10.0, C=0.0),
    label="Placeholder validation parameters",
    source="Internal code-validation placeholder; not fitted to a material.",
    is_placeholder=True,
    notes=(
        "Used to exercise the continuum BHZ plane-wave, topology, and geometry "
        "code paths. Do not interpret as a material model."
    ),
)


PRESETS: dict[str, ContinuumBHZPreset] = {
    PLACEHOLDER_VALIDATION_PRESET.name: PLACEHOLDER_VALIDATION_PRESET,
}


LITERATURE_PRESETS: dict[str, ContinuumBHZPreset] = {}


def get_continuum_bhz_preset(name: str) -> ContinuumBHZPreset:
    """Return a named continuum BHZ preset."""

    try:
        return PRESETS[name]
    except KeyError as exc:
        available = ", ".join(sorted(PRESETS))
        raise KeyError(f"Unknown continuum BHZ preset '{name}'. Available presets: {available}") from exc


def list_continuum_bhz_presets() -> list[str]:
    """Return available preset names."""

    return sorted(PRESETS)
