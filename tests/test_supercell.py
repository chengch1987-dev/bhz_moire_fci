"""Tests for exact commensurate spin-up QWZ supercell folding."""

import numpy as np

from bhzmoire.supercell import (
    folded_indices,
    folded_qwz_energies,
    spin_up_qwz_supercell_dimension,
    spin_up_qwz_supercell_hamiltonian,
)


def test_exact_supercell_dimension_is_two_times_am_squared():
    assert spin_up_qwz_supercell_dimension(4) == 2 * 4 * 4


def test_zero_potential_exact_supercell_matches_folded_qwz_energies():
    kx = 0.13
    ky = -0.21
    mass = -1.0
    a_m = 4
    values = np.linalg.eigvalsh(spin_up_qwz_supercell_hamiltonian(kx, ky, mass, a_m, v0=0.0))
    expected = folded_qwz_energies(kx, ky, mass, a_m)

    np.testing.assert_allclose(values, expected, atol=1e-13)


def test_exact_supercell_scalar_potential_coupling_pattern():
    a_m = 4
    v0 = 0.37
    ham = spin_up_qwz_supercell_hamiltonian(kx=0.0, ky=0.0, m=-1.0, a_m=a_m, v0=v0)
    indices = folded_indices(a_m)
    identity = np.eye(2, dtype=complex)

    for row, row_index in enumerate(indices):
        row_slice = _block_slice(row)
        for col, col_index in enumerate(indices):
            col_slice = _block_slice(col)
            block = ham[row_slice, col_slice].copy()
            if row == col:
                block -= block
            expected = v0 * identity if _are_periodic_neighbors(row_index, col_index, a_m) else 0.0 * identity
            if row == col:
                expected = 0.0 * identity
            np.testing.assert_allclose(block, expected, atol=1e-14)


def _block_slice(block: int) -> slice:
    start = 2 * block
    return slice(start, start + 2)


def _are_periodic_neighbors(a: tuple[int, int], b: tuple[int, int], period: int) -> bool:
    dn1 = (a[0] - b[0]) % period
    dn2 = (a[1] - b[1]) % period
    return (dn1 in (1, period - 1) and dn2 == 0) or (dn2 in (1, period - 1) and dn1 == 0)
