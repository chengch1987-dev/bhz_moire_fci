"""Plane-wave utilities for scalar superlattice potentials."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from bhzmoire.bhz import h_bhz
from bhzmoire.lattice import GIndex, g_vector, scalar_potential_fourier, square_reciprocal_vectors


InternalHamiltonian = Callable[[float, float, float], np.ndarray]


def plane_wave_dimension(g_indices: Sequence[GIndex], n_internal: int) -> int:
    """Return the total Hamiltonian dimension for a plane-wave basis."""

    if n_internal <= 0:
        raise ValueError(f"Internal dimension must be positive, got {n_internal}.")
    return len(g_indices) * n_internal


def scalar_plane_wave_hamiltonian(
    kx: float,
    ky: float,
    m: float,
    a_m: float,
    cutoff: int,
    v0: float,
    *,
    internal_hamiltonian: InternalHamiltonian = h_bhz,
    n_internal: int = 4,
) -> np.ndarray:
    """Return the plane-wave Hamiltonian with scalar superlattice coupling.

    Basis ordering is ``[(G_0, internal), (G_1, internal), ...]``. Diagonal
    blocks are ``internal_hamiltonian(k + G, m)`` and off-diagonal blocks are
    ``V_{G_i - G_j}`` times the internal identity.
    """

    from bhzmoire.lattice import generate_g_indices

    g_indices = generate_g_indices(cutoff)
    return scalar_plane_wave_hamiltonian_from_indices(
        kx,
        ky,
        m,
        a_m,
        g_indices,
        v0,
        internal_hamiltonian=internal_hamiltonian,
        n_internal=n_internal,
    )


def diagonalize_plane_wave_hamiltonian(
    kx: float,
    ky: float,
    m: float,
    a_m: float,
    cutoff: int,
    v0: float,
    *,
    internal_hamiltonian: InternalHamiltonian = h_bhz,
    n_internal: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Return eigenvalues and eigenvectors of the scalar plane-wave Hamiltonian."""

    hamiltonian = scalar_plane_wave_hamiltonian(
        kx,
        ky,
        m,
        a_m,
        cutoff,
        v0,
        internal_hamiltonian=internal_hamiltonian,
        n_internal=n_internal,
    )
    values, vectors = np.linalg.eigh(hamiltonian)
    order = np.argsort(values)
    return values[order], vectors[:, order]


def folded_bhz_energies(
    kx: float,
    ky: float,
    m: float,
    a_m: float,
    cutoff: int,
) -> np.ndarray:
    """Return sorted uncoupled folded BHZ energies for all G vectors."""

    from bhzmoire.lattice import generate_g_vectors

    _, vectors = generate_g_vectors(cutoff, a_m)
    energies = [np.linalg.eigvalsh(h_bhz(kx + gx, ky + gy, m)) for gx, gy in vectors]
    return np.sort(np.concatenate(energies))


def folded_internal_energies(
    kx: float,
    ky: float,
    m: float,
    a_m: float,
    cutoff: int,
    internal_hamiltonian: InternalHamiltonian,
) -> np.ndarray:
    """Return sorted uncoupled folded energies for a supplied internal Hamiltonian."""

    from bhzmoire.lattice import generate_g_vectors

    _, vectors = generate_g_vectors(cutoff, a_m)
    energies = [
        np.linalg.eigvalsh(internal_hamiltonian(kx + gx, ky + gy, m)) for gx, gy in vectors
    ]
    return np.sort(np.concatenate(energies))


def square_mbz_path(
    a_m: float,
    points_per_segment: int = 101,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return the square mBZ path Gamma-X-M-Gamma."""

    g1, g2 = square_reciprocal_vectors(a_m)
    labels = [
        np.array([0.0, 0.0]),
        0.5 * g1,
        0.5 * (g1 + g2),
        np.array([0.0, 0.0]),
    ]
    segments = []
    tick_indices = [0]
    for start, end in zip(labels[:-1], labels[1:]):
        segment = np.linspace(start, end, points_per_segment, endpoint=False)
        segments.append(segment)
        tick_indices.append(tick_indices[-1] + len(segment))
    momenta = np.vstack([*segments, labels[-1][None, :]])

    distances = np.zeros(len(momenta), dtype=float)
    distances[1:] = np.cumsum(np.linalg.norm(np.diff(momenta, axis=0), axis=1))
    return momenta, distances, tick_indices


def diagonalize_path(
    momenta: np.ndarray,
    m: float,
    a_m: float,
    cutoff: int,
    v0: float,
    *,
    internal_hamiltonian: InternalHamiltonian = h_bhz,
    n_internal: int = 4,
) -> np.ndarray:
    """Return sorted plane-wave energies along a list of momenta."""

    return np.array(
        [
            diagonalize_plane_wave_hamiltonian(
                kx,
                ky,
                m,
                a_m,
                cutoff,
                v0,
                internal_hamiltonian=internal_hamiltonian,
                n_internal=n_internal,
            )[0]
            for kx, ky in momenta
        ]
    )


def uniform_mbz_mesh(nk: int, a_m: float) -> np.ndarray:
    """Return an ``nk x nk`` uniform mesh over the square mBZ."""

    if nk < 1:
        raise ValueError(f"Mesh size must be positive, got {nk}.")
    g1, g2 = square_reciprocal_vectors(a_m)
    fractions = (np.arange(nk, dtype=float) + 0.5) / nk - 0.5
    return np.array([[fx * g1 + fy * g2 for fy in fractions] for fx in fractions])


def diagonalize_uniform_mesh(
    nk: int,
    m: float,
    a_m: float,
    cutoff: int,
    v0: float,
    *,
    internal_hamiltonian: InternalHamiltonian = h_bhz,
    n_internal: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a uniform mBZ mesh and sorted miniband energies on it."""

    mesh = uniform_mbz_mesh(nk, a_m)
    bands = np.empty((nk, nk, plane_wave_dimension_from_cutoff(cutoff, n_internal)), dtype=float)
    for ix in range(nk):
        for iy in range(nk):
            kx, ky = mesh[ix, iy]
            bands[ix, iy] = diagonalize_plane_wave_hamiltonian(
                kx,
                ky,
                m,
                a_m,
                cutoff,
                v0,
                internal_hamiltonian=internal_hamiltonian,
                n_internal=n_internal,
            )[0]
    return mesh, bands


def plane_wave_dimension_from_cutoff(cutoff: int, n_internal: int = 4) -> int:
    """Return plane-wave dimension for a square G cutoff."""

    if cutoff < 0:
        raise ValueError(f"Cutoff must be non-negative, got {cutoff}.")
    return (2 * cutoff + 1) ** 2 * n_internal


def miniband_metrics(bands: np.ndarray) -> dict[str, np.ndarray]:
    """Return bandwidths, isolation gaps, and flatness ratios for minibands."""

    if bands.ndim < 2:
        raise ValueError(f"Expected at least two band-array dimensions, got {bands.shape}.")
    n_bands = bands.shape[-1]
    flat_bands = bands.reshape(-1, n_bands)
    band_min = np.min(flat_bands, axis=0)
    band_max = np.max(flat_bands, axis=0)
    bandwidths = band_max - band_min
    gaps = np.full(n_bands, np.nan, dtype=float)
    for band in range(n_bands):
        neighbor_gaps = []
        if band > 0:
            neighbor_gaps.append(band_min[band] - band_max[band - 1])
        if band + 1 < n_bands:
            neighbor_gaps.append(band_min[band + 1] - band_max[band])
        if neighbor_gaps:
            gaps[band] = min(neighbor_gaps)
    flatness = np.divide(gaps, bandwidths, out=np.full_like(gaps, np.nan), where=bandwidths > 0.0)
    return {"bandwidth": bandwidths, "gap": gaps, "flatness": flatness}


def pair_miniband_metrics(bands: np.ndarray) -> dict[str, np.ndarray]:
    """Return bandwidths, isolation gaps, and flatness ratios for adjacent band pairs."""

    if bands.shape[-1] % 2 != 0:
        raise ValueError(f"Pair metrics require an even number of bands, got {bands.shape[-1]}.")
    flat_bands = bands.reshape(-1, bands.shape[-1])
    pair_bands = flat_bands.reshape(flat_bands.shape[0], -1, 2)
    pair_min = np.min(pair_bands, axis=(0, 2))
    pair_max = np.max(pair_bands, axis=(0, 2))
    bandwidths = pair_max - pair_min

    n_pairs = len(bandwidths)
    gaps = np.full(n_pairs, np.nan, dtype=float)
    for pair in range(n_pairs):
        neighbor_gaps = []
        if pair > 0:
            neighbor_gaps.append(pair_min[pair] - pair_max[pair - 1])
        if pair + 1 < n_pairs:
            neighbor_gaps.append(pair_min[pair + 1] - pair_max[pair])
        if neighbor_gaps:
            gaps[pair] = min(neighbor_gaps)
    flatness = np.divide(gaps, bandwidths, out=np.full_like(gaps, np.nan), where=bandwidths > 0.0)
    return {"bandwidth": bandwidths, "gap": gaps, "flatness": flatness}


def max_adjacent_pair_splitting(bands: np.ndarray) -> float:
    """Return ``max |E_{2j+1}(k) - E_{2j}(k)|`` over adjacent pairs."""

    if bands.shape[-1] % 2 != 0:
        raise ValueError(f"Pair splitting requires an even number of bands, got {bands.shape[-1]}.")
    flat_bands = bands.reshape(-1, bands.shape[-1])
    pair_bands = flat_bands.reshape(flat_bands.shape[0], -1, 2)
    return float(np.max(np.abs(pair_bands[:, :, 1] - pair_bands[:, :, 0])))


def scalar_plane_wave_hamiltonian_from_indices(
    kx: float,
    ky: float,
    m: float,
    a_m: float,
    g_indices: Sequence[GIndex],
    v0: float,
    *,
    internal_hamiltonian: InternalHamiltonian = h_bhz,
    n_internal: int = 4,
) -> np.ndarray:
    """Return a scalar plane-wave Hamiltonian for an explicit G-index list."""

    dim = plane_wave_dimension(g_indices, n_internal)
    matrix = np.zeros((dim, dim), dtype=complex)
    identity = np.eye(n_internal, dtype=complex)

    for row, row_index in enumerate(g_indices):
        row_slice = _block_slice(row, n_internal)
        row_g = g_vector(row_index, a_m)
        for col, col_index in enumerate(g_indices):
            col_slice = _block_slice(col, n_internal)
            delta_index = (row_index[0] - col_index[0], row_index[1] - col_index[1])
            potential = scalar_potential_fourier(delta_index, v0)
            if potential != 0.0:
                matrix[row_slice, col_slice] += potential * identity

        matrix[row_slice, row_slice] += internal_hamiltonian(kx + row_g[0], ky + row_g[1], m)

    return matrix


def _block_slice(block_index: int, n_internal: int) -> slice:
    """Return the matrix slice for one plane-wave block."""

    start = block_index * n_internal
    return slice(start, start + n_internal)
