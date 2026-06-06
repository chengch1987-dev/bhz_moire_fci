"""Tests for continuum BHZ plane-wave miniband utilities."""

from __future__ import annotations

import numpy as np

from bhzmoire.continuum_bhz import ContinuumBHZParams, bhz_block
from bhzmoire.continuum_geometry import (
    diagonalize_miniband_mesh,
    fhs_chern_from_band_vectors,
    miniband_topology_geometry_diagnostics,
    quantum_geometry_from_band_vectors,
)
from bhzmoire.continuum_plane_wave import (
    diagonalize_plane_wave_hamiltonian,
    folded_bhz_eigenvalues,
    generate_g_vectors,
    moire_reciprocal_vectors,
    plane_wave_dimension,
    plane_wave_hamiltonian,
    scalar_potential_fourier,
    square_moire_reciprocal_vectors,
)


def sample_params() -> ContinuumBHZParams:
    return ContinuumBHZParams(A=365.0, B=700.0, D=50.0, M=-10.0, C=0.0)


def block_slice(block: int) -> slice:
    return slice(2 * block, 2 * block + 2)


def test_square_moire_reciprocal_vectors_have_expected_units():
    g1, g2 = square_moire_reciprocal_vectors(20.0)
    np.testing.assert_allclose(g1, [2.0 * np.pi / 20.0, 0.0])
    np.testing.assert_allclose(g2, [0.0, 2.0 * np.pi / 20.0])
    generic_g1, generic_g2 = moire_reciprocal_vectors(20.0, lattice_type="square")
    np.testing.assert_allclose(g1, generic_g1)
    np.testing.assert_allclose(g2, generic_g2)


def test_triangular_reciprocal_vectors_have_expected_geometry():
    b1, b2 = moire_reciprocal_vectors(30.0, lattice_type="triangular")
    expected_length = 4.0 * np.pi / (np.sqrt(3.0) * 30.0)
    np.testing.assert_allclose(np.linalg.norm(b1), expected_length)
    np.testing.assert_allclose(np.linalg.norm(b2), expected_length)
    np.testing.assert_allclose(np.dot(b1, b2) / (np.linalg.norm(b1) * np.linalg.norm(b2)), -0.5)


def test_plane_wave_dimension_is_two_times_number_of_g_vectors():
    assert plane_wave_dimension(0) == 2
    assert plane_wave_dimension(1) == 18
    assert plane_wave_dimension(2) == 50


def test_zero_potential_plane_wave_hamiltonian_is_block_diagonal_in_g():
    params = sample_params()
    LM = 30.0
    Gcut = 1
    kx = 0.013
    ky = -0.021
    indices, vectors = generate_g_vectors(Gcut, LM)
    ham = plane_wave_hamiltonian(kx, ky, params, LM, Gcut, V0=0.0)

    for row, vector in enumerate(vectors):
        for col in range(len(indices)):
            block = ham[block_slice(row), block_slice(col)]
            if row == col:
                expected = bhz_block(kx + vector[0], ky + vector[1], params)
            else:
                expected = np.zeros((2, 2), dtype=complex)
            np.testing.assert_allclose(block, expected, atol=1e-14)


def test_zero_potential_triangular_hamiltonian_is_block_diagonal_in_g():
    params = sample_params()
    LM = 30.0
    Gcut = 1
    kx = 0.013
    ky = -0.021
    indices, vectors = generate_g_vectors(Gcut, LM, lattice_type="triangular")
    ham = plane_wave_hamiltonian(
        kx,
        ky,
        params,
        LM,
        Gcut,
        V0=0.0,
        lattice_type="triangular",
        potential_type="triangular_one_shell",
    )

    for row, vector in enumerate(vectors):
        for col in range(len(indices)):
            block = ham[block_slice(row), block_slice(col)]
            if row == col:
                expected = bhz_block(kx + vector[0], ky + vector[1], params)
            else:
                expected = np.zeros((2, 2), dtype=complex)
            np.testing.assert_allclose(block, expected, atol=1e-14)


def test_zero_potential_eigenvalues_match_folded_bhz_union():
    params = sample_params()
    values, _vectors = diagonalize_plane_wave_hamiltonian(0.017, -0.019, params, LM=25.0, Gcut=1, V0=0.0)
    expected = folded_bhz_eigenvalues(0.017, -0.019, params, LM=25.0, Gcut=1)
    np.testing.assert_allclose(values, expected, atol=1e-11)


def test_scalar_potential_couples_only_first_reciprocal_shell():
    params = sample_params()
    LM = 25.0
    Gcut = 1
    V0 = 2.5
    indices, vectors = generate_g_vectors(Gcut, LM)
    ham = plane_wave_hamiltonian(0.0, 0.0, params, LM, Gcut, V0=V0)
    identity = np.eye(2, dtype=complex)

    for row, row_index in enumerate(indices):
        for col, col_index in enumerate(indices):
            block = ham[block_slice(row), block_slice(col)].copy()
            if row == col:
                block -= bhz_block(vectors[row, 0], vectors[row, 1], params)
            delta = (row_index[0] - col_index[0], row_index[1] - col_index[1])
            expected = scalar_potential_fourier(delta, V0) * identity
            np.testing.assert_allclose(block, expected, atol=1e-14)


def test_triangular_first_shell_potential_has_six_fourier_components():
    V0 = 2.5
    phi = 0.37
    nonzero = []
    for n1 in range(-2, 3):
        for n2 in range(-2, 3):
            value = scalar_potential_fourier((n1, n2), V0, potential_type="triangular_one_shell", phi=phi)
            if abs(value) > 0.0:
                nonzero.append((n1, n2, value))
    assert {(n1, n2) for n1, n2, _value in nonzero} == {(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)}
    for n1, n2, value in nonzero:
        conjugate = scalar_potential_fourier((-n1, -n2), V0, potential_type="triangular_one_shell", phi=phi)
        np.testing.assert_allclose(value, np.conj(conjugate))


def test_plane_wave_hamiltonian_is_hermitian_and_eigenvalues_are_real():
    params = sample_params()
    ham = plane_wave_hamiltonian(0.031, 0.027, params, LM=28.0, Gcut=1, V0=1.7)
    np.testing.assert_allclose(ham, ham.conj().T, atol=1e-14)
    values = np.linalg.eigvalsh(ham)
    np.testing.assert_allclose(values.imag if np.iscomplexobj(values) else 0.0, 0.0, atol=1e-14)


def test_triangular_plane_wave_hamiltonian_is_hermitian_and_eigenvalues_are_real():
    params = sample_params()
    ham = plane_wave_hamiltonian(
        0.031,
        0.027,
        params,
        LM=28.0,
        Gcut=1,
        V0=1.7,
        lattice_type="triangular",
        potential_type="triangular_one_shell",
        phi=0.41,
    )
    np.testing.assert_allclose(ham, ham.conj().T, atol=1e-14)
    values = np.linalg.eigvalsh(ham)
    np.testing.assert_allclose(values.imag if np.iscomplexobj(values) else 0.0, 0.0, atol=1e-14)


def test_square_generic_hamiltonian_matches_original_defaults():
    params = sample_params()
    original = plane_wave_hamiltonian(0.019, -0.023, params, LM=25.0, Gcut=1, V0=2.0)
    generic = plane_wave_hamiltonian(
        0.019,
        -0.023,
        params,
        LM=25.0,
        Gcut=1,
        V0=2.0,
        lattice_type="square",
        potential_type="square_one_shell",
    )
    np.testing.assert_allclose(generic, original, atol=1e-14)


def test_continuum_miniband_mesh_shapes_are_expected():
    mesh = diagonalize_miniband_mesh(Nk=4, params=sample_params(), LM=25.0, Gcut=1, V0=1.0)
    assert mesh.momenta.shape == (4, 4, 2)
    assert mesh.eigenvalues.shape == (4, 4, 18)
    assert mesh.eigenvectors.shape == (4, 4, 18, 18)


def test_fhs_chern_is_gauge_invariant_and_integer_for_sample_band():
    mesh = diagonalize_miniband_mesh(Nk=5, params=sample_params(), LM=25.0, Gcut=0, V0=0.0)
    vectors = mesh.eigenvectors[:, :, :, 0]
    chern, phases = fhs_chern_from_band_vectors(vectors)

    rng = np.random.default_rng(1234)
    phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=vectors.shape[:2]))
    gauge_rotated = vectors * phase[..., None]
    rotated_chern, rotated_phases = fhs_chern_from_band_vectors(gauge_rotated)

    assert abs(chern - np.rint(chern)) < 1e-12
    np.testing.assert_allclose(rotated_chern, chern, atol=1e-12)
    np.testing.assert_allclose(rotated_phases, phases, atol=1e-12)


def test_projector_geometry_is_gauge_invariant():
    mesh = diagonalize_miniband_mesh(Nk=5, params=sample_params(), LM=25.0, Gcut=0, V0=0.0)
    vectors = mesh.eigenvectors[:, :, :, 0]
    geometry = quantum_geometry_from_band_vectors(vectors, LM=25.0)

    rng = np.random.default_rng(5678)
    phase = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=vectors.shape[:2]))
    rotated_geometry = quantum_geometry_from_band_vectors(vectors * phase[..., None], LM=25.0)

    for key in ("berry_curvature", "metric_trace", "ideal_violation"):
        assert geometry[key].shape == (5, 5)
        np.testing.assert_allclose(rotated_geometry[key], geometry[key], atol=1e-10)


def test_miniband_topology_geometry_diagnostics_have_required_scalars_and_sheets():
    mesh = diagonalize_miniband_mesh(Nk=4, params=sample_params(), LM=25.0, Gcut=1, V0=1.0)
    diagnostics = miniband_topology_geometry_diagnostics(mesh, band=0, LM=25.0)

    for key in (
        "chern",
        "bandwidth",
        "direct_gap",
        "indirect_gap",
        "flatness_ratio",
    ):
        assert np.isfinite(diagnostics[key])
    assert np.isfinite(diagnostics["berry_curvature_rel_fluctuation"]) or np.isinf(
        diagnostics["berry_curvature_rel_fluctuation"]
    )
    for key in ("berry_curvature", "metric_trace", "ideal_violation"):
        assert diagnostics[key].shape == (4, 4)
        assert np.all(np.isfinite(diagnostics[key]))
