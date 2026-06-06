"""Continuum one-spin-block BHZ Hamiltonian in physical units.

Conventions:
    kx, ky are measured in 1/nm.
    Energies are measured in meV.
    A is in meV nm.
    B and D are in meV nm^2.
    M and C are in meV.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


SIGMA_0 = np.eye(2, dtype=complex)
SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)


@dataclass(frozen=True)
class ContinuumBHZParams:
    """Physical-parameter set for one continuum BHZ spin block."""

    A: float
    B: float
    D: float
    M: float
    C: float = 0.0


def epsilon(kx: float, ky: float, params: ContinuumBHZParams) -> float:
    """Return epsilon(k) = C - D |k|^2 in meV."""

    k2 = kx * kx + ky * ky
    return float(params.C - params.D * k2)


def bhz_block(kx: float, ky: float, params: ContinuumBHZParams) -> np.ndarray:
    """Return the 2 x 2 continuum BHZ one-spin-block Hamiltonian."""

    k2 = kx * kx + ky * ky
    mass = params.M - params.B * k2
    return (
        epsilon(kx, ky, params) * SIGMA_0
        + params.A * kx * SIGMA_X
        + params.A * ky * SIGMA_Y
        + mass * SIGMA_Z
    )


def eigensystem_bhz_block(
    kx: float,
    ky: float,
    params: ContinuumBHZParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Return eigenpairs of the one-spin-block continuum BHZ Hamiltonian."""

    values, vectors = np.linalg.eigh(bhz_block(kx, ky, params))
    order = np.argsort(values)
    return values[order], vectors[:, order]


def bhz_block_eigenvalues(kx: float, ky: float, params: ContinuumBHZParams) -> np.ndarray:
    """Return sorted eigenvalues of the one-spin-block continuum BHZ Hamiltonian."""

    return eigensystem_bhz_block(kx, ky, params)[0]
