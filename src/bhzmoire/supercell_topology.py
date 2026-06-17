"""Topology diagnostics for exact spin-up QWZ supercell minibands."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg

from bhzmoire.plane_wave import uniform_mbz_mesh
from bhzmoire.supercell import (
    folded_indices,
    spin_up_qwz_supercell_dimension,
    spin_up_qwz_supercell_hamiltonian,
)


@dataclass(frozen=True)
class SupercellBandMesh:
    """Eigenpairs and diagnostics on a uniform reduced-Brillouin-zone mesh."""

    momenta: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    band_offset: int
    target_band: int


def supercell_sewing_matrices(a_m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return boundary sewing matrices for shifts by reduced periods.

    The folded basis is ordered as ``(n1, n2, orbital)``.  ``Sx`` and ``Sy``
    implement the cyclic basis relabelings for ``k -> k + b1`` and
    ``k -> k + b2`` respectively, with ``n1 -> n1 + 1`` or
    ``n2 -> n2 + 1`` modulo ``a_m``.
    """

    indices = folded_indices(a_m)
    dim = spin_up_qwz_supercell_dimension(a_m)
    index_to_block = {index: block for block, index in enumerate(indices)}
    sx = np.zeros((dim, dim), dtype=complex)
    sy = np.zeros((dim, dim), dtype=complex)

    for source_block, (n1, n2) in enumerate(indices):
        for orbital in range(2):
            source = 2 * source_block + orbital
            dest_x = 2 * index_to_block[((n1 + 1) % a_m, n2)] + orbital
            dest_y = 2 * index_to_block[(n1, (n2 + 1) % a_m)] + orbital
            sx[dest_x, source] = 1.0
            sy[dest_y, source] = 1.0

    return sx, sy


def compute_supercell_eigenvectors(
    m: float,
    a_m: int,
    v0: float,
    nk: int,
    *,
    band: int,
    bands_around: int = 1,
) -> SupercellBandMesh:
    """Return eigenvectors on an ``nk x nk`` reduced-BZ mesh.

    Only the target band and the requested neighboring bands are computed.
    The returned eigenvectors have shape ``(nk, nk, n_selected, dim)``.
    """

    if nk < 2:
        raise ValueError(f"FHS mesh requires nk >= 2, got {nk}.")
    dim = spin_up_qwz_supercell_dimension(a_m)
    if not 0 <= band < dim:
        raise ValueError(f"Band index {band} outside range 0..{dim - 1}.")
    if bands_around < 0:
        raise ValueError(f"bands_around must be nonnegative, got {bands_around}.")

    lower = max(0, band - bands_around)
    upper = min(dim - 1, band + bands_around)
    n_selected = upper - lower + 1
    mesh = uniform_mbz_mesh(nk, float(a_m))
    eigenvalues = np.empty((nk, nk, n_selected), dtype=float)
    eigenvectors = np.empty((nk, nk, n_selected, dim), dtype=complex)

    for ix in range(nk):
        for iy in range(nk):
            kx, ky = mesh[ix, iy]
            values, vectors = scipy.linalg.eigh(
                spin_up_qwz_supercell_hamiltonian(kx, ky, m, a_m, v0),
                subset_by_index=(lower, upper),
            )
            eigenvalues[ix, iy] = values
            eigenvectors[ix, iy] = vectors.T

    norms = np.linalg.norm(eigenvectors, axis=-1, keepdims=True)
    eigenvectors = eigenvectors / norms
    return SupercellBandMesh(mesh, eigenvalues, eigenvectors, lower, band)


def fhs_chern_from_vectors(
    vectors: np.ndarray,
    *,
    sx: np.ndarray | None = None,
    sy: np.ndarray | None = None,
    min_overlap: float = 1e-12,
) -> tuple[float, np.ndarray]:
    """Return FHS Chern number and plaquette phase grid for a vector mesh.

    ``vectors[ix, iy]`` is a normalized isolated-band eigenvector.  Boundary
    links use ``sx`` and ``sy`` when supplied; interior links are ordinary
    overlaps.  ``sx``/``sy`` map the folded basis at ``k`` to the basis at
    ``k + b``; wrapped endpoint coefficients are therefore transformed by the
    adjoint matrix before taking overlaps.  Passing ``None`` gives the
    no-sewing diagnostic.
    """

    if vectors.ndim != 3:
        raise ValueError(f"Expected vector mesh with shape (nk, nk, dim), got {vectors.shape}.")
    nk_x, nk_y, dim = vectors.shape
    if nk_x != nk_y:
        raise ValueError(f"Expected a square mesh, got {nk_x} x {nk_y}.")
    if sx is not None and sx.shape != (dim, dim):
        raise ValueError(f"sx has shape {sx.shape}, expected {(dim, dim)}.")
    if sy is not None and sy.shape != (dim, dim):
        raise ValueError(f"sy has shape {sy.shape}, expected {(dim, dim)}.")

    normalized = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    link_x = np.empty((nk_x, nk_y), dtype=complex)
    link_y = np.empty((nk_x, nk_y), dtype=complex)
    for ix in range(nk_x):
        for iy in range(nk_y):
            next_x = normalized[(ix + 1) % nk_x, iy]
            next_y = normalized[ix, (iy + 1) % nk_y]
            if ix + 1 == nk_x and sx is not None:
                next_x = sx.conj().T @ next_x
            if iy + 1 == nk_y and sy is not None:
                next_y = sy.conj().T @ next_y
            link_x[ix, iy] = _unit_overlap(normalized[ix, iy], next_x, min_overlap)
            link_y[ix, iy] = _unit_overlap(normalized[ix, iy], next_y, min_overlap)

    curvature = np.empty((nk_x, nk_y), dtype=float)
    for ix in range(nk_x):
        for iy in range(nk_y):
            plaquette = (
                link_x[ix, iy]
                * link_y[(ix + 1) % nk_x, iy]
                * np.conj(link_x[ix, (iy + 1) % nk_y])
                * np.conj(link_y[ix, iy])
            )
            curvature[ix, iy] = float(np.angle(plaquette))

    return float(np.sum(curvature) / (2.0 * np.pi)), curvature


def isolated_band_diagnostics(mesh: SupercellBandMesh) -> dict[str, float | bool]:
    """Return bandwidth and isolation gaps for the target band on the mesh."""

    local_band = mesh.target_band - mesh.band_offset
    bands = mesh.eigenvalues.reshape(-1, mesh.eigenvalues.shape[-1])
    band_min = np.min(bands, axis=0)
    band_max = np.max(bands, axis=0)
    bandwidth = float(band_max[local_band] - band_min[local_band])

    lower_gap = np.nan
    upper_gap = np.nan
    direct_lower_gap = np.nan
    direct_upper_gap = np.nan
    if local_band > 0:
        lower_gap = float(band_min[local_band] - band_max[local_band - 1])
        direct_lower_gap = float(np.min(mesh.eigenvalues[:, :, local_band] - mesh.eigenvalues[:, :, local_band - 1]))
    if local_band + 1 < mesh.eigenvalues.shape[-1]:
        upper_gap = float(band_min[local_band + 1] - band_max[local_band])
        direct_upper_gap = float(np.min(mesh.eigenvalues[:, :, local_band + 1] - mesh.eigenvalues[:, :, local_band]))

    indirect_gap = float(np.nanmin([lower_gap, upper_gap]))
    direct_gap = float(np.nanmin([direct_lower_gap, direct_upper_gap]))
    flatness = indirect_gap / bandwidth if bandwidth > 0.0 else np.nan
    return {
        "bandwidth": bandwidth,
        "gap": indirect_gap,
        "flatness": float(flatness),
        "lower_gap": lower_gap,
        "upper_gap": upper_gap,
        "direct_gap": direct_gap,
        "isolated": bool(direct_gap > 1e-10),
        "reliable": bool(indirect_gap > 0.0 and direct_gap > 1e-10),
    }


def supercell_band_chern(
    m: float,
    a_m: int,
    v0: float,
    nk: int,
    *,
    band: int,
    bands_around: int = 1,
    min_overlap: float = 1e-12,
) -> dict[str, object]:
    """Compute sewn and no-sewing FHS Chern diagnostics for one miniband."""

    mesh = compute_supercell_eigenvectors(
        m,
        a_m,
        v0,
        nk,
        band=band,
        bands_around=bands_around,
    )
    local_band = band - mesh.band_offset
    sx, sy = supercell_sewing_matrices(a_m)
    vectors = mesh.eigenvectors[:, :, local_band, :]
    chern, curvature = fhs_chern_from_vectors(vectors, sx=sx, sy=sy, min_overlap=min_overlap)
    chern_no_sewing, curvature_no_sewing = fhs_chern_from_vectors(
        vectors,
        min_overlap=min_overlap,
    )
    return {
        "mesh": mesh,
        "chern": chern,
        "curvature": curvature,
        "chern_no_sewing": chern_no_sewing,
        "curvature_no_sewing": curvature_no_sewing,
        **isolated_band_diagnostics(mesh),
    }


def _unit_overlap(vec_a: np.ndarray, vec_b: np.ndarray, min_abs: float) -> complex:
    overlap = complex(np.vdot(vec_a, vec_b))
    magnitude = abs(overlap)
    if magnitude < min_abs:
        raise ValueError(
            f"Band-link overlap magnitude {magnitude:.3e} is below threshold {min_abs:.3e}."
        )
    return overlap / magnitude
