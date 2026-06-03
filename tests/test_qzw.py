"""Tests for the ordinary QWZ model and spectral flattening."""

import numpy as np

from bhzmoire.qzw import (
    h_qwz,
    h_qwz_flat,
    lower_band_projector,
    lower_band_vector,
    lower_band_vector_flat,
)
from bhzmoire.topology import fhs_chern_number


def test_hamiltonian_is_hermitian_for_random_k_points():
    rng = np.random.default_rng(1234)
    for kx, ky, m in rng.uniform(-np.pi, np.pi, size=(25, 3)):
        ham = h_qwz(kx, ky, m)
        np.testing.assert_allclose(ham, ham.conj().T, atol=1e-14)


def test_flattened_hamiltonian_has_unit_spectrum():
    rng = np.random.default_rng(5678)
    for kx, ky in rng.uniform(-np.pi, np.pi, size=(25, 2)):
        vals = np.linalg.eigvalsh(h_qwz_flat(kx, ky, m=-1.0))
        np.testing.assert_allclose(vals, [-1.0, 1.0], atol=1e-12)


def test_lower_band_projector_is_hermitian_and_idempotent():
    rng = np.random.default_rng(9012)
    for kx, ky in rng.uniform(-np.pi, np.pi, size=(25, 2)):
        projector = lower_band_projector(kx, ky, m=-1.0)
        np.testing.assert_allclose(projector, projector.conj().T, atol=1e-14)
        np.testing.assert_allclose(projector @ projector, projector, atol=1e-14)


def test_fhs_chern_numbers_for_qwz_phases():
    cherns = {
        m: fhs_chern_number(lambda kx, ky, mass=m: lower_band_vector(kx, ky, mass), nk=31)
        for m in (-3.0, -1.0, 1.0, 3.0)
    }

    assert abs(cherns[-3.0]) < 1e-10
    assert abs(cherns[3.0]) < 1e-10
    assert np.isclose(abs(cherns[-1.0]), 1.0, atol=1e-10)
    assert np.isclose(abs(cherns[1.0]), 1.0, atol=1e-10)
    assert np.sign(cherns[-1.0]) == -np.sign(cherns[1.0])


def test_fhs_chern_numbers_match_after_flattening():
    for mass in (-3.0, -1.0, 1.0, 3.0):
        ordinary_chern = fhs_chern_number(
            lambda kx, ky, m=mass: lower_band_vector(kx, ky, m), nk=31
        )
        flat_chern = fhs_chern_number(
            lambda kx, ky, m=mass: lower_band_vector_flat(kx, ky, m), nk=31
        )
        np.testing.assert_allclose(flat_chern, ordinary_chern, atol=1e-10)
