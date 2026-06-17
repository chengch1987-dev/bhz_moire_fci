"""Square moire/superlattice geometry utilities."""

from __future__ import annotations

import numpy as np


GIndex = tuple[int, int]


def square_reciprocal_vectors(a_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return square-superlattice reciprocal vectors ``G1`` and ``G2``."""

    if a_m <= 0.0:
        raise ValueError(f"Superlattice period must be positive, got {a_m}.")
    magnitude = 2.0 * np.pi / a_m
    return np.array([magnitude, 0.0]), np.array([0.0, magnitude])


def generate_g_indices(cutoff: int) -> list[GIndex]:
    """Return integer pairs ``(n1, n2)`` with ``|n1|, |n2| <= cutoff``."""

    if cutoff < 0:
        raise ValueError(f"Cutoff must be non-negative, got {cutoff}.")
    return [(n1, n2) for n1 in range(-cutoff, cutoff + 1) for n2 in range(-cutoff, cutoff + 1)]


def g_vector(index: GIndex, a_m: float) -> np.ndarray:
    """Return ``n1 G1 + n2 G2`` for a square superlattice."""

    g1, g2 = square_reciprocal_vectors(a_m)
    n1, n2 = index
    return n1 * g1 + n2 * g2


def generate_g_vectors(cutoff: int, a_m: float) -> tuple[list[GIndex], np.ndarray]:
    """Return reciprocal-vector indices and vector values for a square cutoff."""

    indices = generate_g_indices(cutoff)
    vectors = np.array([g_vector(index, a_m) for index in indices], dtype=float)
    return indices, vectors


def scalar_potential_fourier(index: GIndex, v0: float) -> complex:
    """Return Fourier coefficient for ``2 V0 [cos(G1.r) + cos(G2.r)]``."""

    if index in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        return complex(v0)
    return 0.0 + 0.0j
