"""Tests for the spin-conserved BHZ model."""

import numpy as np

from bhzmoire.bhz import (
    h_bhz,
    h_bhz_flat,
    lower_band_vector_down,
    lower_band_vector_up,
    time_reversal_unitary,
)
from bhzmoire.topology import fhs_chern_number


def test_bhz_hamiltonian_is_hermitian_for_random_k_points():
    rng = np.random.default_rng(1357)
    for kx, ky, m in rng.uniform(-np.pi, np.pi, size=(25, 3)):
        ham = h_bhz(kx, ky, m)
        np.testing.assert_allclose(ham, ham.conj().T, atol=1e-14)


def test_bhz_satisfies_time_reversal_relation():
    rng = np.random.default_rng(2468)
    unitary_t = time_reversal_unitary()
    for kx, ky in rng.uniform(-np.pi, np.pi, size=(25, 2)):
        transformed = unitary_t @ h_bhz(kx, ky, m=-1.0).conj() @ unitary_t.conj().T
        np.testing.assert_allclose(transformed, h_bhz(-kx, -ky, m=-1.0), atol=1e-14)


def test_spin_up_and_down_cherns_are_opposite():
    chern_up = fhs_chern_number(lambda kx, ky: lower_band_vector_up(kx, ky, -1.0), nk=31)
    chern_down = fhs_chern_number(lambda kx, ky: lower_band_vector_down(kx, ky, -1.0), nk=31)

    np.testing.assert_allclose(chern_up, -chern_down, atol=1e-10)
    np.testing.assert_allclose(abs(chern_up), 1.0, atol=1e-10)


def test_total_charge_chern_is_zero_in_topological_regime():
    chern_up = fhs_chern_number(lambda kx, ky: lower_band_vector_up(kx, ky, -1.0), nk=31)
    chern_down = fhs_chern_number(lambda kx, ky: lower_band_vector_down(kx, ky, -1.0), nk=31)

    np.testing.assert_allclose(chern_up + chern_down, 0.0, atol=1e-10)


def test_flattened_bhz_has_two_negative_and_two_positive_unit_bands():
    rng = np.random.default_rng(9753)
    for kx, ky in rng.uniform(-np.pi, np.pi, size=(25, 2)):
        values = np.linalg.eigvalsh(h_bhz_flat(kx, ky, m=-1.0))
        np.testing.assert_allclose(values, [-1.0, -1.0, 1.0, 1.0], atol=1e-12)
