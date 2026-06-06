"""Tests for exact-supercell QWZ geometry diagnostics."""

import numpy as np

from bhzmoire.supercell_geometry import (
    band_projector,
    quantum_metric_trace_grid,
    reduced_bz_plaquette_area,
    supercell_band_geometry,
)
from bhzmoire.supercell_topology import SupercellBandMesh, compute_supercell_eigenvectors, supercell_sewing_matrices


def test_band_projector_is_hermitian_and_idempotent():
    vector = np.array([1.0, 1.0j, -0.5], dtype=complex)
    projector = band_projector(vector)

    np.testing.assert_allclose(projector, projector.conj().T, atol=1e-14)
    np.testing.assert_allclose(projector @ projector, projector, atol=1e-14)


def test_metric_quantities_are_finite_and_nonnegative():
    mesh = compute_supercell_eigenvectors(m=-1.0, a_m=6, v0=0.4, nk=9, band=24, bands_around=1)
    result = supercell_band_geometry(mesh, a_m=6)

    assert np.all(np.isfinite(result["metric_trace"]))
    assert np.all(result["metric_trace"] >= -1e-10)
    assert np.all(np.isfinite(result["ideal_violation"]))
    assert np.min(result["ideal_violation"]) >= -1e-8
    assert np.isfinite(result["mean_T_over_abs_mean_omega"])
    assert np.isfinite(result["max_T_over_abs_mean_omega"])
    assert np.isfinite(result["mean_trace_g_over_abs_mean_omega"])
    np.testing.assert_allclose(
        result["mean_T_over_abs_mean_omega"],
        result["ideal_violation_mean"] / abs(result["berry_mean"]),
        rtol=1e-12,
    )


def test_berry_curvature_integral_matches_sewn_fhs_chern():
    mesh = compute_supercell_eigenvectors(m=-1.0, a_m=6, v0=0.4, nk=9, band=24, bands_around=1)
    result = supercell_band_geometry(mesh, a_m=6)
    area = reduced_bz_plaquette_area(a_m=6, nk=9)
    integrated_chern = np.sum(result["berry_curvature"]) * area / (2.0 * np.pi)

    np.testing.assert_allclose(integrated_chern, result["chern"], atol=1e-12)


def test_geometry_diagnostics_are_invariant_under_random_phase_rotations():
    mesh = compute_supercell_eigenvectors(m=-1.0, a_m=6, v0=0.4, nk=9, band=24, bands_around=1)
    result = supercell_band_geometry(mesh, a_m=6)

    rng = np.random.default_rng(4321)
    phases = np.exp(2j * np.pi * rng.random(mesh.eigenvectors.shape[:3]))
    rotated_mesh = SupercellBandMesh(
        mesh.momenta,
        mesh.eigenvalues,
        mesh.eigenvectors * phases[:, :, :, None],
        mesh.band_offset,
        mesh.target_band,
    )
    rotated = supercell_band_geometry(rotated_mesh, a_m=6)

    np.testing.assert_allclose(rotated["berry_curvature"], result["berry_curvature"], atol=1e-12)
    np.testing.assert_allclose(rotated["metric_trace"], result["metric_trace"], atol=1e-10)


def test_boundary_sewing_is_used_for_projector_metric_links():
    a_m = 2
    nk = 3
    dim = 2 * a_m * a_m
    sx, _ = supercell_sewing_matrices(a_m)
    first = np.zeros(dim, dtype=complex)
    first[0] = 1.0
    sewn_boundary_partner = sx.conj().T @ first
    vectors = np.zeros((nk, nk, dim), dtype=complex)
    vectors[:] = first
    vectors[-1, 0] = sewn_boundary_partner

    g_xx_sewn, _, _ = quantum_metric_trace_grid(vectors, a_m, use_sewing=True)
    g_xx_plain, _, _ = quantum_metric_trace_grid(vectors, a_m, use_sewing=False)

    np.testing.assert_allclose(g_xx_sewn[-1, 0], 0.0, atol=1e-14)
    assert g_xx_plain[-1, 0] > 0.0
