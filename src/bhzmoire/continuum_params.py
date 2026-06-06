"""Continuum BHZ parameter presets.

The presets in this module are labels for reproducible scans. Placeholder
presets are code-validation values only. Literature/material presets should be
added only when their source and unit conversion are documented.
"""

from __future__ import annotations

from dataclasses import dataclass, field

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
    recommended: dict[str, object] = field(default_factory=dict)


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


CD3AS2_MIAO_SQUARE_DELTA_M5_PRESET = ContinuumBHZPreset(
    name="cd3as2_miao_square_delta_m5",
    params=ContinuumBHZParams(A=88.9, B=135.0, D=-115.0, M=-2.5, C=0.0),
    label="Cd3As2 square artificial moire BHZ, delta=-5 meV",
    source=(
        "Miao/Rashidi/Dai, 'Artificial moire engineering for an ideal BHZ model'. "
        "Mapped to this code convention by D=-m0, B=-m1, M=delta/2."
    ),
    is_placeholder=False,
    notes=(
        "First physical single-particle target for the square scalar-potential solver. "
        "The source uses m0=11.5 eV A^2, m1=-13.5 eV A^2, v=0.889 eV A, "
        "delta=-5 meV, and V0=4 meV for a C4 square-potential example."
    ),
    recommended={"LM_nm": 50.0, "V0_meV": 4.0, "delta_meV": -5.0},
)


CD3AS2_MIAO_SQUARE_DELTA_SCAN_PRESET = ContinuumBHZPreset(
    name="cd3as2_miao_square_delta_scan",
    params=ContinuumBHZParams(A=88.9, B=135.0, D=-115.0, M=0.0, C=0.0),
    label="Cd3As2 square artificial moire BHZ delta-scan template",
    source=(
        "Miao/Rashidi/Dai, 'Artificial moire engineering for an ideal BHZ model'. "
        "Use M=delta/2 for each scan point."
    ),
    is_placeholder=False,
    notes=(
        "Template for square C4 scans. Recommended initial ranges: LM=[40,50,60] nm, "
        "delta=[-8,-6,-5,-4,-2,0,2] meV, V0=[0,2,3,4,5,6,8] meV, "
        "Gcut=[2,3], Nk=[15,21], with Nk=31 reserved for follow-up convergence."
    ),
    recommended={
        "LM_nm": [40.0, 50.0, 60.0],
        "delta_meV": [-8.0, -6.0, -5.0, -4.0, -2.0, 0.0, 2.0],
        "V0_meV": [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
        "Gcut": [2, 3],
        "Nk": [15, 21],
    },
)


CD3AS2_TAN_VALENCE_8NM_TRIANGULAR_PRESET = ContinuumBHZPreset(
    name="cd3as2_tan_valence_8nm_triangular",
    params=ContinuumBHZParams(A=88.9, B=-135.0, D=-115.0, M=8.45, C=0.0),
    label="Cd3As2 8 nm triangular electrostatic superlattice, valence-band target",
    source=(
        "Tan/Reddy/Fu/Devakul, Cd3As2 8 nm film triangular electrostatic superlattice. "
        "Mapped from delta=16.9 meV, v=88.9 meV nm, alpha1=250 meV nm^2, "
        "alpha2=20 meV nm^2 by B=-(alpha1+alpha2)/2, D=-(alpha1-alpha2)/2, M=delta/2."
    ),
    is_placeholder=False,
    notes=(
        "Active single-particle triangular/C3 scan preset. This is a single-particle "
        "reproduction/scan stage only; it does not include interactions or many-body calculations."
    ),
    recommended={"aM_nm": 20.0, "phi": 0.0, "V0_meV": 10.0},
)


QUEUED_PRESET_NOTES: dict[str, str] = {
    "sb2te3_tan_2p5nm": (
        "Queued only. Tan/Reddy/Fu/Devakul Sb2Te3 setup uses C3 potentials; do not use "
        "with the current square-potential scan as a reproduction."
    ),
    "hgTe_7nm_reference": (
        "Queued reference only. Standard HgTe/CdTe 7 nm BHZ parameters are useful for "
        "sign/topology checks, but are not a Cd3As2 artificial moire target."
    ),
    "massive_dirac_tan_control": (
        "Queued negative-control idea only. The Tan/Devakul massive-Dirac control is not "
        "the same as the quadratic BHZ model used by the current square solver."
    ),
}


PRESETS: dict[str, ContinuumBHZPreset] = {
    PLACEHOLDER_VALIDATION_PRESET.name: PLACEHOLDER_VALIDATION_PRESET,
    CD3AS2_MIAO_SQUARE_DELTA_M5_PRESET.name: CD3AS2_MIAO_SQUARE_DELTA_M5_PRESET,
    CD3AS2_MIAO_SQUARE_DELTA_SCAN_PRESET.name: CD3AS2_MIAO_SQUARE_DELTA_SCAN_PRESET,
    CD3AS2_TAN_VALENCE_8NM_TRIANGULAR_PRESET.name: CD3AS2_TAN_VALENCE_8NM_TRIANGULAR_PRESET,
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
