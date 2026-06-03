"""Ordinary two-band Qi-Wu-Zhang model utilities.

The Hamiltonian convention is

    h(k) = sin(kx) sigma_x + sin(ky) sigma_y
           + (m + cos(kx) + cos(ky)) sigma_z.
"""

from __future__ import annotations

import numpy as np


SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
IDENTITY_2 = np.eye(2, dtype=complex)


def pauli_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return copies of the Pauli matrices in the x, y, z order."""

    return SIGMA_X.copy(), SIGMA_Y.copy(), SIGMA_Z.copy()


def d_vector(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the QWZ d-vector at momentum ``(kx, ky)``."""

    return np.array(
        [np.sin(kx), np.sin(ky), m + np.cos(kx) + np.cos(ky)],
        dtype=float,
    )


def h_qwz(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the 2 x 2 QWZ Bloch Hamiltonian."""

    dx, dy, dz = d_vector(kx, ky, m)
    return dx * SIGMA_X + dy * SIGMA_Y + dz * SIGMA_Z


def h_qwz_flat(kx: float, ky: float, m: float, min_norm: float = 1e-12) -> np.ndarray:
    """Return the spectrally flattened QWZ Hamiltonian ``h / |d|``.

    Raises:
        ValueError: If ``|d|`` is too small to define a stable flattening.
    """

    d = d_vector(kx, ky, m)
    norm = float(np.linalg.norm(d))
    if norm < min_norm:
        raise ValueError(
            f"Cannot flatten QWZ Hamiltonian at |d|={norm:.3e}; "
            f"minimum allowed norm is {min_norm:.3e}."
        )
    return h_qwz(kx, ky, m) / norm


def eigensystem_qwz(kx: float, ky: float, m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return QWZ eigenvalues and eigenvectors sorted by ascending energy.

    The columns of the returned eigenvector matrix are the normalized
    eigenvectors associated with the sorted eigenvalues.
    """

    values, vectors = np.linalg.eigh(h_qwz(kx, ky, m))
    order = np.argsort(values)
    return values[order], vectors[:, order]


def eigensystem_qwz_flat(kx: float, ky: float, m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return flattened-QWZ eigenpairs sorted by ascending energy."""

    values, vectors = np.linalg.eigh(h_qwz_flat(kx, ky, m))
    order = np.argsort(values)
    return values[order], vectors[:, order]


def lower_band_vector(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the normalized lower-band eigenvector."""

    _, vectors = eigensystem_qwz(kx, ky, m)
    return vectors[:, 0]


def lower_band_vector_flat(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the normalized lower-band eigenvector of the flattened Hamiltonian."""

    _, vectors = eigensystem_qwz_flat(kx, ky, m)
    return vectors[:, 0]


def lower_band_projector(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the rank-one projector onto the lower QWZ band."""

    vector = lower_band_vector(kx, ky, m)
    return np.outer(vector, vector.conj())
