"""Tests for noninteracting moire BHZ miniband calculations."""

import numpy as np

from bhzmoire.bhz import h_up
from bhzmoire.plane_wave import (
    diagonalize_plane_wave_hamiltonian,
    diagonalize_uniform_mesh,
    folded_bhz_energies,
    folded_internal_energies,
    max_adjacent_pair_splitting,
    miniband_metrics,
    pair_miniband_metrics,
    scalar_plane_wave_hamiltonian,
)


def test_moire_bhz_plane_wave_hamiltonian_is_hermitian():
    ham = scalar_plane_wave_hamiltonian(
        kx=0.21,
        ky=-0.34,
        m=-1.0,
        a_m=2.5,
        cutoff=1,
        v0=0.15,
    )

    np.testing.assert_allclose(ham, ham.conj().T, atol=1e-14)


def test_zero_potential_recovers_folded_bhz_energies():
    kx = 0.11
    ky = -0.27
    mass = -1.0
    a_m = 2.3
    cutoff = 1

    values, _ = diagonalize_plane_wave_hamiltonian(kx, ky, mass, a_m, cutoff, v0=0.0)
    expected = folded_bhz_energies(kx, ky, mass, a_m, cutoff)

    np.testing.assert_allclose(values, expected, atol=1e-13)


def test_miniband_metrics_are_qualitatively_stable_from_cutoff_one_to_two():
    params = {"nk": 3, "m": -1.0, "a_m": 12.0, "v0": 0.01}
    _, bands_c1 = diagonalize_uniform_mesh(cutoff=1, **params)
    _, bands_c2 = diagonalize_uniform_mesh(cutoff=2, **params)
    metrics_c1 = miniband_metrics(bands_c1)
    metrics_c2 = miniband_metrics(bands_c2)

    center_c1 = bands_c1.shape[-1] // 2
    center_c2 = bands_c2.shape[-1] // 2
    window_c1 = slice(center_c1 - 2, center_c1 + 2)
    window_c2 = slice(center_c2 - 2, center_c2 + 2)

    np.testing.assert_allclose(
        metrics_c2["bandwidth"][window_c2],
        metrics_c1["bandwidth"][window_c1],
        rtol=0.25,
        atol=0.02,
    )
    assert np.all(np.isfinite(metrics_c1["gap"][window_c1]))
    assert np.all(np.isfinite(metrics_c2["gap"][window_c2]))


def test_full_bhz_scalar_potential_preserves_adjacent_pair_degeneracy():
    _, bands = diagonalize_uniform_mesh(nk=3, m=-1.0, a_m=2.5, cutoff=1, v0=0.12)

    assert max_adjacent_pair_splitting(bands) < 1e-12


def test_pair_metrics_remove_artificial_individual_degeneracy_gap():
    bands = np.array(
        [
            [[0.0, 0.0, 2.0, 2.0]],
            [[0.5, 0.5, 2.6, 2.6]],
        ]
    )
    individual = miniband_metrics(bands)
    pair = pair_miniband_metrics(bands)

    np.testing.assert_allclose(individual["gap"][0], -individual["bandwidth"][0])
    np.testing.assert_allclose(pair["bandwidth"][0], 0.5)
    np.testing.assert_allclose(pair["gap"][0], 1.5)
    np.testing.assert_allclose(pair["flatness"][0], 3.0)


def test_spin_up_block_zero_potential_recovers_folded_qwz_energies():
    kx = 0.11
    ky = -0.27
    mass = -1.0
    a_m = 2.3
    cutoff = 1

    values, _ = diagonalize_plane_wave_hamiltonian(
        kx,
        ky,
        mass,
        a_m,
        cutoff,
        v0=0.0,
        internal_hamiltonian=h_up,
        n_internal=2,
    )
    expected = folded_internal_energies(kx, ky, mass, a_m, cutoff, h_up)

    np.testing.assert_allclose(values, expected, atol=1e-13)
