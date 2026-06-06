"""Tests for continuum one-spin-block BHZ utilities."""

from __future__ import annotations

import numpy as np

from bhzmoire.continuum_bhz import ContinuumBHZParams, bhz_block, eigensystem_bhz_block


def sample_params() -> ContinuumBHZParams:
    return ContinuumBHZParams(A=365.0, B=700.0, D=50.0, M=-10.0, C=0.0)


def test_bhz_block_is_hermitian():
    hamiltonian = bhz_block(0.07, -0.04, sample_params())
    np.testing.assert_allclose(hamiltonian, hamiltonian.conj().T, atol=1e-14)


def test_bhz_block_eigenvalues_are_real():
    values, vectors = eigensystem_bhz_block(0.11, 0.03, sample_params())
    np.testing.assert_allclose(values.imag if np.iscomplexobj(values) else 0.0, 0.0, atol=1e-14)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(2), atol=1e-14)
