"""Topological invariants for isolated Bloch bands."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


EigenvectorFunction = Callable[[float, float], np.ndarray]


def _normalized_vector(vector: np.ndarray, min_norm: float) -> np.ndarray:
    """Return a normalized one-dimensional complex vector."""

    arr = np.asarray(vector, dtype=complex)
    if arr.ndim != 1:
        raise ValueError(f"Expected a one-dimensional eigenvector, got shape {arr.shape}.")
    norm = float(np.linalg.norm(arr))
    if norm < min_norm:
        raise ValueError(f"Eigenvector norm {norm:.3e} is below threshold {min_norm:.3e}.")
    return arr / norm


def _unit_overlap(vec_a: np.ndarray, vec_b: np.ndarray, min_abs: float) -> complex:
    """Return the U(1) phase of the overlap between two normalized vectors."""

    overlap = complex(np.vdot(vec_a, vec_b))
    magnitude = abs(overlap)
    if magnitude < min_abs:
        raise ValueError(
            f"Band-link overlap magnitude {magnitude:.3e} is below threshold {min_abs:.3e}."
        )
    return overlap / magnitude


def fhs_chern_number(
    eigenvector_fn: EigenvectorFunction,
    nk: int,
    *,
    min_norm: float = 1e-12,
    min_overlap: float = 1e-12,
) -> float:
    """Compute the Fukui-Hatsugai-Suzuki Chern number on an ``nk x nk`` mesh.

    Args:
        eigenvector_fn: Function returning a normalized single-band eigenvector
            for momenta ``(kx, ky)``.
        nk: Number of equally spaced points along each Brillouin-zone direction.
        min_norm: Smallest accepted eigenvector norm before normalization.
        min_overlap: Smallest accepted nearest-neighbor overlap magnitude.

    Returns:
        The Chern number from summing principal plaquette phases over the torus.
    """

    if nk < 2:
        raise ValueError(f"FHS mesh requires nk >= 2, got {nk}.")

    momenta = 2.0 * np.pi * np.arange(nk, dtype=float) / nk
    vectors = [
        [_normalized_vector(eigenvector_fn(kx, ky), min_norm) for ky in momenta]
        for kx in momenta
    ]

    link_x = np.empty((nk, nk), dtype=complex)
    link_y = np.empty((nk, nk), dtype=complex)
    for ix in range(nk):
        for iy in range(nk):
            link_x[ix, iy] = _unit_overlap(
                vectors[ix][iy], vectors[(ix + 1) % nk][iy], min_overlap
            )
            link_y[ix, iy] = _unit_overlap(
                vectors[ix][iy], vectors[ix][(iy + 1) % nk], min_overlap
            )

    phase_sum = 0.0
    for ix in range(nk):
        for iy in range(nk):
            plaquette = (
                link_x[ix, iy]
                * link_y[(ix + 1) % nk, iy]
                * np.conj(link_x[ix, (iy + 1) % nk])
                * np.conj(link_y[ix, iy])
            )
            phase_sum += float(np.angle(plaquette))

    return phase_sum / (2.0 * np.pi)
