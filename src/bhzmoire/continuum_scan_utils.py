"""Small helpers for continuum BHZ single-particle scans."""

from __future__ import annotations

from bhzmoire.continuum_bhz import ContinuumBHZParams


def params_with_delta(params: ContinuumBHZParams, delta_meV: float) -> ContinuumBHZParams:
    """Return parameters with ``M=delta/2`` in this code convention."""

    return ContinuumBHZParams(A=params.A, B=params.B, D=params.D, M=0.5 * float(delta_meV), C=params.C)


def num_g_vectors(Gcut: int) -> int:
    """Return ``N_G=(2*Gcut+1)^2``."""

    if Gcut < 0:
        raise ValueError(f"Gcut must be non-negative, got {Gcut}.")
    return (2 * Gcut + 1) ** 2


def resolve_band_index(
    Gcut: int,
    band_selector: str = "top_valence",
    band_index: int | None = None,
) -> int:
    """Resolve a zero-based miniband index for one spin block.

    For the two-orbital plane-wave basis with ``N_G=(2*Gcut+1)^2``, the
    valence-like half has indices ``0`` through ``N_G-1`` and the
    conduction-like half starts at ``N_G`` when the unperturbed bands are
    ordered by energy. Thus:

    - ``top_valence`` -> ``N_G - 1``
    - ``bottom_conduction`` -> ``N_G``
    - ``index`` -> supplied ``band_index``
    """

    n_g = num_g_vectors(Gcut)
    dim = 2 * n_g
    if band_selector == "top_valence":
        index = n_g - 1
    elif band_selector == "bottom_conduction":
        index = n_g
    elif band_selector == "index":
        if band_index is None:
            raise ValueError("--band-index is required when --band-selector index is used.")
        index = int(band_index)
    else:
        raise ValueError(f"Unknown band selector '{band_selector}'.")
    if index < 0 or index >= dim:
        raise ValueError(f"Band index {index} is outside [0,{dim}) for Gcut={Gcut}.")
    return index


def near_gap_band_indices(Gcut: int, window: int = 4) -> list[int]:
    """Return near-gap band indices around the valence/conduction split.

    For ``N_G=(2*Gcut+1)^2``, this returns
    ``N_G-window, ..., N_G-1, N_G, ..., N_G+window-1``.
    With the default ``window=4`` this is exactly the eight-band set requested
    for the Miao square Cd3As2 near-gap scan.
    """

    if window <= 0:
        raise ValueError(f"window must be positive, got {window}.")
    n_g = num_g_vectors(Gcut)
    dim = 2 * n_g
    indices = list(range(n_g - window, n_g + window))
    if indices[0] < 0 or indices[-1] >= dim:
        raise ValueError(f"Near-gap window {window} is too large for Gcut={Gcut}.")
    return indices


def near_gap_band_label(Gcut: int, band: int) -> str:
    """Return a label relative to the one-spin-block gap."""

    n_g = num_g_vectors(Gcut)
    offset = band - n_g
    if offset < 0:
        return f"valence{offset}"
    if offset == 0:
        return "conduction+0"
    return f"conduction+{offset}"
