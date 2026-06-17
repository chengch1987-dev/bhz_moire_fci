"""Exact commensurate supercell folding for spin-up QWZ blocks."""

from __future__ import annotations

import numpy as np
import scipy.linalg

from bhzmoire.bhz import h_up


FoldedIndex = tuple[int, int]


def folded_indices(a_m: int) -> list[FoldedIndex]:
    """Return folded momentum indices ``(n1, n2)`` for integer ``a_m``."""

    _validate_integer_period(a_m)
    return [(n1, n2) for n1 in range(a_m) for n2 in range(a_m)]


def folded_momentum(index: FoldedIndex, a_m: int) -> np.ndarray:
    """Return ``(2 pi / a_m) * (n1, n2)`` for a folded index."""

    _validate_integer_period(a_m)
    n1, n2 = index
    scale = 2.0 * np.pi / a_m
    return scale * np.array([n1, n2], dtype=float)


def spin_up_qwz_supercell_hamiltonian(
    kx: float,
    ky: float,
    m: float,
    a_m: int,
    v0: float,
) -> np.ndarray:
    """Return exact folded spin-up QWZ supercell Hamiltonian.

    The basis is ``[(n1, n2, orbital)]`` with ``n1,n2=0,...,a_m-1``.
    The scalar potential couples periodic nearest folded-index neighbors by
    amplitude ``v0`` times the 2 x 2 orbital identity.
    """

    indices = folded_indices(a_m)
    dim = spin_up_qwz_supercell_dimension(a_m)
    matrix = np.zeros((dim, dim), dtype=complex)
    identity = np.eye(2, dtype=complex)
    index_to_block = {index: block for block, index in enumerate(indices)}

    for block, index in enumerate(indices):
        block_slice = _block_slice(block)
        momentum = folded_momentum(index, a_m)
        matrix[block_slice, block_slice] = h_up(kx + momentum[0], ky + momentum[1], m)

        n1, n2 = index
        for neighbor in (
            ((n1 + 1) % a_m, n2),
            ((n1 - 1) % a_m, n2),
            (n1, (n2 + 1) % a_m),
            (n1, (n2 - 1) % a_m),
        ):
            neighbor_slice = _block_slice(index_to_block[neighbor])
            matrix[block_slice, neighbor_slice] += v0 * identity

    return matrix


def spin_up_qwz_supercell_dimension(a_m: int) -> int:
    """Return exact spin-up QWZ supercell dimension ``2 * a_m * a_m``."""

    _validate_integer_period(a_m)
    return 2 * a_m * a_m


def diagonalize_spin_up_qwz_supercell(
    kx: float,
    ky: float,
    m: float,
    a_m: int,
    v0: float,
    *,
    subset_by_index: tuple[int, int] | None = None,
) -> np.ndarray:
    """Return sorted exact supercell eigenvalues, optionally for an index subset."""

    hamiltonian = spin_up_qwz_supercell_hamiltonian(kx, ky, m, a_m, v0)
    return scipy.linalg.eigvalsh(hamiltonian, subset_by_index=subset_by_index)


def folded_qwz_energies(kx: float, ky: float, m: float, a_m: int) -> np.ndarray:
    """Return sorted spin-up QWZ energies over all folded momenta."""

    energies = []
    for index in folded_indices(a_m):
        momentum = folded_momentum(index, a_m)
        energies.append(np.linalg.eigvalsh(h_up(kx + momentum[0], ky + momentum[1], m)))
    return np.sort(np.concatenate(energies))


def _block_slice(block: int) -> slice:
    """Return the 2-orbital slice for one folded momentum block."""

    start = 2 * block
    return slice(start, start + 2)


def _validate_integer_period(a_m: int) -> None:
    """Validate integer supercell period."""

    if not isinstance(a_m, int):
        raise TypeError(f"Exact supercell period must be an integer, got {type(a_m).__name__}.")
    if a_m <= 0:
        raise ValueError(f"Exact supercell period must be positive, got {a_m}.")
