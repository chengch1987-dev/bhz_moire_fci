"""Spin-conserved BHZ model built from time-reversed QWZ blocks."""

from __future__ import annotations

import numpy as np

from bhzmoire.qzw import h_qwz, h_qwz_flat


SPIN_I_SY = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex)
ORBITAL_IDENTITY = np.eye(2, dtype=complex)


def h_up(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the spin-up QWZ block."""

    return h_qwz(kx, ky, m)


def h_down(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the time-reversed spin-down QWZ block."""

    return h_qwz(-kx, -ky, m).conj()


def h_bhz(kx: float, ky: float, m: float) -> np.ndarray:
    """Return ``diag(h_up, h_down)`` in spin-block order."""

    return _block_diagonal_2x2(h_up(kx, ky, m), h_down(kx, ky, m))


def h_up_flat(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the flattened spin-up QWZ block."""

    return h_qwz_flat(kx, ky, m)


def h_down_flat(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the flattened time-reversed spin-down QWZ block."""

    return h_qwz_flat(-kx, -ky, m).conj()


def h_bhz_flat(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the block-diagonal flattened spin-conserved BHZ Hamiltonian."""

    return _block_diagonal_2x2(h_up_flat(kx, ky, m), h_down_flat(kx, ky, m))


def time_reversal_unitary() -> np.ndarray:
    """Return the unitary part of ``T = i s_y K`` with orbital identity."""

    return np.kron(SPIN_I_SY, ORBITAL_IDENTITY)


def eigensystem_up(kx: float, ky: float, m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return spin-up eigenpairs sorted by ascending energy."""

    return _sorted_eigensystem(h_up(kx, ky, m))


def eigensystem_down(kx: float, ky: float, m: float) -> tuple[np.ndarray, np.ndarray]:
    """Return spin-down eigenpairs sorted by ascending energy."""

    return _sorted_eigensystem(h_down(kx, ky, m))


def lower_band_vector_up(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the normalized spin-up lower-band eigenvector."""

    _, vectors = eigensystem_up(kx, ky, m)
    return vectors[:, 0]


def lower_band_vector_down(kx: float, ky: float, m: float) -> np.ndarray:
    """Return the normalized spin-down lower-band eigenvector."""

    _, vectors = eigensystem_down(kx, ky, m)
    return vectors[:, 0]


def _block_diagonal_2x2(block_a: np.ndarray, block_b: np.ndarray) -> np.ndarray:
    """Return a 4 x 4 matrix with two 2 x 2 diagonal blocks."""

    matrix = np.zeros((4, 4), dtype=complex)
    matrix[:2, :2] = block_a
    matrix[2:, 2:] = block_b
    return matrix


def _sorted_eigensystem(hamiltonian: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return eigenpairs sorted by ascending eigenvalue."""

    values, vectors = np.linalg.eigh(hamiltonian)
    order = np.argsort(values)
    return values[order], vectors[:, order]
