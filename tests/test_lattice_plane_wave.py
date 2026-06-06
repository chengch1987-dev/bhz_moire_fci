"""Tests for square superlattice geometry and plane-wave utilities."""

import numpy as np

from bhzmoire.bhz import h_bhz
from bhzmoire.lattice import (
    generate_g_vectors,
    scalar_potential_fourier,
    square_reciprocal_vectors,
)
from bhzmoire.plane_wave import (
    plane_wave_dimension,
    scalar_plane_wave_hamiltonian_from_indices,
)


def test_square_reciprocal_vector_list_contains_zero_and_first_shell():
    a_m = 5.0
    indices, vectors = generate_g_vectors(cutoff=1, a_m=a_m)
    vector_by_index = dict(zip(indices, vectors))
    g1, g2 = square_reciprocal_vectors(a_m)

    np.testing.assert_allclose(vector_by_index[(0, 0)], [0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(vector_by_index[(1, 0)], g1, atol=1e-14)
    np.testing.assert_allclose(vector_by_index[(-1, 0)], -g1, atol=1e-14)
    np.testing.assert_allclose(vector_by_index[(0, 1)], g2, atol=1e-14)
    np.testing.assert_allclose(vector_by_index[(0, -1)], -g2, atol=1e-14)


def test_scalar_potential_fourier_coefficients_obey_reality_condition():
    cutoff = 2
    v0 = 0.25
    indices = [(n1, n2) for n1 in range(-cutoff, cutoff + 1) for n2 in range(-cutoff, cutoff + 1)]
    for index in indices:
        opposite = (-index[0], -index[1])
        np.testing.assert_allclose(
            scalar_potential_fourier(index, v0),
            np.conj(scalar_potential_fourier(opposite, v0)),
            atol=1e-14,
        )


def test_plane_wave_hamiltonian_dimension_is_ng_times_internal_dimension():
    indices, _ = generate_g_vectors(cutoff=1, a_m=5.0)
    n_internal = 4
    ham = scalar_plane_wave_hamiltonian_from_indices(
        kx=0.2,
        ky=-0.1,
        m=-1.0,
        a_m=5.0,
        g_indices=indices,
        v0=0.1,
        n_internal=n_internal,
    )

    expected_dim = plane_wave_dimension(indices, n_internal)
    assert ham.shape == (expected_dim, expected_dim)


def test_zero_potential_plane_wave_hamiltonian_is_bhz_block_diagonal():
    a_m = 4.0
    kx = 0.17
    ky = -0.31
    mass = -1.0
    n_internal = 4
    indices, vectors = generate_g_vectors(cutoff=1, a_m=a_m)
    ham = scalar_plane_wave_hamiltonian_from_indices(
        kx=kx,
        ky=ky,
        m=mass,
        a_m=a_m,
        g_indices=indices,
        v0=0.0,
        n_internal=n_internal,
    )

    expected = np.zeros_like(ham)
    for block, vector in enumerate(vectors):
        start = block * n_internal
        block_slice = slice(start, start + n_internal)
        expected[block_slice, block_slice] = h_bhz(kx + vector[0], ky + vector[1], mass)

    np.testing.assert_allclose(ham, expected, atol=1e-14)


def test_finite_potential_plane_wave_coupling_pattern():
    a_m = 4.0
    kx = 0.17
    ky = -0.31
    mass = -1.0
    v0 = 0.23
    n_internal = 4
    indices, vectors = generate_g_vectors(cutoff=1, a_m=a_m)
    ham = scalar_plane_wave_hamiltonian_from_indices(
        kx=kx,
        ky=ky,
        m=mass,
        a_m=a_m,
        g_indices=indices,
        v0=v0,
        n_internal=n_internal,
    )
    identity = np.eye(n_internal, dtype=complex)

    for row, row_index in enumerate(indices):
        row_slice = _block_slice(row, n_internal)
        for col, col_index in enumerate(indices):
            col_slice = _block_slice(col, n_internal)
            block = ham[row_slice, col_slice].copy()
            if row == col:
                block -= h_bhz(kx + vectors[row, 0], ky + vectors[row, 1], mass)

            delta_index = (row_index[0] - col_index[0], row_index[1] - col_index[1])
            if delta_index in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                expected = v0 * identity
            else:
                expected = np.zeros((n_internal, n_internal), dtype=complex)
            np.testing.assert_allclose(block, expected, atol=1e-14)


def test_scalar_potential_fourier_reconstructs_real_space_potential():
    a_m = 3.7
    v0 = -0.41
    g1, g2 = square_reciprocal_vectors(a_m)
    indices = [(n1, n2) for n1 in range(-1, 2) for n2 in range(-1, 2)]
    points = np.array(
        [
            [0.0, 0.0],
            [0.13 * a_m, 0.27 * a_m],
            [0.5 * a_m, 0.25 * a_m],
            [0.91 * a_m, 0.73 * a_m],
        ]
    )

    for point in points:
        reconstructed = sum(
            scalar_potential_fourier(index, v0)
            * np.exp(1.0j * np.dot(index[0] * g1 + index[1] * g2, point))
            for index in indices
        )
        expected = 2.0 * v0 * (np.cos(np.dot(g1, point)) + np.cos(np.dot(g2, point)))
        np.testing.assert_allclose(reconstructed, expected, atol=1e-14)


def _block_slice(block: int, n_internal: int) -> slice:
    start = block * n_internal
    return slice(start, start + n_internal)
