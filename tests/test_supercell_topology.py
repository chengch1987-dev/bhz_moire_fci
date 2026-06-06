"""Tests for exact-supercell QWZ topology diagnostics."""

import numpy as np

from bhzmoire.supercell import spin_up_qwz_supercell_dimension
from bhzmoire.supercell_topology import (
    compute_supercell_eigenvectors,
    fhs_chern_from_vectors,
    supercell_band_chern,
    supercell_sewing_matrices,
)


def test_am_one_reproduces_qwz_lower_band_chern_phase_diagram():
    topological = supercell_band_chern(m=-1.0, a_m=1, v0=0.0, nk=21, band=0)
    trivial = supercell_band_chern(m=-3.0, a_m=1, v0=0.0, nk=21, band=0)

    np.testing.assert_allclose(abs(topological["chern"]), 1.0, atol=1e-12)
    np.testing.assert_allclose(trivial["chern"], 0.0, atol=1e-12)


def test_sewing_matrices_are_unitary_permutations():
    sx, sy = supercell_sewing_matrices(5)
    identity = np.eye(spin_up_qwz_supercell_dimension(5), dtype=complex)

    np.testing.assert_allclose(sx.conj().T @ sx, identity, atol=1e-14)
    np.testing.assert_allclose(sy.conj().T @ sy, identity, atol=1e-14)
    assert np.all(np.sum(np.abs(sx), axis=0) == 1.0)
    assert np.all(np.sum(np.abs(sx), axis=1) == 1.0)
    assert np.all(np.sum(np.abs(sy), axis=0) == 1.0)
    assert np.all(np.sum(np.abs(sy), axis=1) == 1.0)


def test_sewn_boundary_links_are_gauge_invariant_under_random_phases():
    mesh = compute_supercell_eigenvectors(
        m=-1.0,
        a_m=4,
        v0=0.35,
        nk=9,
        band=0,
        bands_around=1,
    )
    sx, sy = supercell_sewing_matrices(4)
    vectors = mesh.eigenvectors[:, :, 0, :]
    chern, _ = fhs_chern_from_vectors(vectors, sx=sx, sy=sy)

    rng = np.random.default_rng(1234)
    phases = np.exp(2j * np.pi * rng.random(vectors.shape[:2]))
    rotated = vectors * phases[:, :, None]
    rotated_chern, _ = fhs_chern_from_vectors(rotated, sx=sx, sy=sy)

    np.testing.assert_allclose(rotated_chern, chern, atol=1e-12)


def test_sum_of_cherns_over_all_small_isolated_bands_is_zero():
    a_m = 3
    dim = spin_up_qwz_supercell_dimension(a_m)
    cherns = [
        supercell_band_chern(m=-1.0, a_m=a_m, v0=0.7, nk=7, band=band)["chern"]
        for band in range(dim)
    ]

    np.testing.assert_allclose(np.sum(cherns), 0.0, atol=1e-12)


def test_candidate_band_chern_is_close_to_integer_when_isolated():
    result = supercell_band_chern(m=-0.5, a_m=12, v0=1.2, nk=7, band=8)

    assert result["reliable"]
    np.testing.assert_allclose(result["chern"], np.rint(result["chern"]), atol=1e-10)
