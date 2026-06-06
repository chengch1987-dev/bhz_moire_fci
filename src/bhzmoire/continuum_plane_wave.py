"""Continuum BHZ plane-wave miniband utilities in physical units."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from bhzmoire.continuum_bhz import ContinuumBHZParams, bhz_block, bhz_block_eigenvalues


GIndex = tuple[int, int]


def moire_reciprocal_vectors(LM: float, lattice_type: str = "square") -> tuple[np.ndarray, np.ndarray]:
    """Return primitive moire reciprocal vectors in 1/nm.

    ``square`` keeps the original convention ``G1=(2*pi/LM,0)``,
    ``G2=(0,2*pi/LM)``.

    ``triangular`` uses real-space period ``LM=aM`` and reciprocal basis
    ``b1=(2*pi/aM)*(1,-1/sqrt(3))``, ``b2=(2*pi/aM)*(0,2/sqrt(3))``.
    The two reciprocal basis vectors have equal length and enclose 120 degrees;
    the first shell is represented by ``±b1``, ``±b2``, and ``±(b1+b2)``.
    """

    if LM <= 0.0:
        raise ValueError(f"LM must be positive, got {LM}.")
    scale = 2.0 * np.pi / LM
    if lattice_type == "square":
        return np.array([scale, 0.0], dtype=float), np.array([0.0, scale], dtype=float)
    if lattice_type == "triangular":
        return (
            scale * np.array([1.0, -1.0 / np.sqrt(3.0)], dtype=float),
            scale * np.array([0.0, 2.0 / np.sqrt(3.0)], dtype=float),
        )
    raise ValueError(f"Unknown lattice_type '{lattice_type}'.")


def square_moire_reciprocal_vectors(LM: float) -> tuple[np.ndarray, np.ndarray]:
    """Return square moire reciprocal vectors in 1/nm for period ``LM`` in nm."""

    return moire_reciprocal_vectors(LM, lattice_type="square")


def generate_g_indices(Gcut: int) -> list[GIndex]:
    """Return square-cutoff reciprocal-lattice indices ``(n1,n2)``."""

    if Gcut < 0:
        raise ValueError(f"Gcut must be non-negative, got {Gcut}.")
    return [(n1, n2) for n2 in range(-Gcut, Gcut + 1) for n1 in range(-Gcut, Gcut + 1)]


def g_vector(index: GIndex, LM: float, lattice_type: str = "square") -> np.ndarray:
    """Return ``n1 G1 + n2 G2`` in 1/nm."""

    g1, g2 = moire_reciprocal_vectors(LM, lattice_type=lattice_type)
    return index[0] * g1 + index[1] * g2


def generate_g_vectors(Gcut: int, LM: float, lattice_type: str = "square") -> tuple[list[GIndex], np.ndarray]:
    """Return reciprocal indices and vectors for the plane-wave cutoff."""

    indices = generate_g_indices(Gcut)
    vectors = np.asarray([g_vector(index, LM, lattice_type=lattice_type) for index in indices], dtype=float)
    return indices, vectors


def plane_wave_dimension(Gcut: int) -> int:
    """Return dimension ``2 * (2Gcut + 1)^2`` for one BHZ spin block."""

    if Gcut < 0:
        raise ValueError(f"Gcut must be non-negative, got {Gcut}.")
    return 2 * (2 * Gcut + 1) ** 2


def scalar_potential_fourier(
    delta_index: GIndex,
    V0: float,
    potential_type: str = "square_one_shell",
    phi: float = 0.0,
) -> complex:
    """Return scalar-potential Fourier coefficient for an index difference.

    ``square_one_shell`` is the original potential:
    ``V_{±G1}=V0`` and ``V_{±G2}=V0``.

    ``triangular_one_shell`` uses positive first-shell index vectors
    ``(1,0)``, ``(0,1)``, and ``(1,1)``. It represents
    ``V(r)=2 V0 sum_j cos(g_j.r + phi)`` with
    ``V_{+g_j}=V0 exp(i phi)`` and ``V_{-g_j}=V0 exp(-i phi)``.
    """

    if potential_type == "square_one_shell":
        return complex(float(V0)) if delta_index in ((1, 0), (-1, 0), (0, 1), (0, -1)) else 0.0j
    if potential_type == "triangular_one_shell":
        positive = ((1, 0), (0, 1), (1, 1))
        negative = tuple((-i, -j) for i, j in positive)
        if delta_index in positive:
            return complex(float(V0) * np.exp(1j * phi))
        if delta_index in negative:
            return complex(float(V0) * np.exp(-1j * phi))
        return 0.0j
    raise ValueError(f"Unknown potential_type '{potential_type}'.")


def plane_wave_hamiltonian(
    kx: float,
    ky: float,
    params: ContinuumBHZParams,
    LM: float,
    Gcut: int,
    V0: float,
    lattice_type: str = "square",
    potential_type: str = "square_one_shell",
    phi: float = 0.0,
) -> np.ndarray:
    """Return the continuum BHZ scalar-superlattice plane-wave Hamiltonian.

    Basis ordering is ``[(G0, orbital 0), (G0, orbital 1), (G1, orbital 0), ...]``.
    ``kx``, ``ky``, and reciprocal vectors are in 1/nm. Energies and ``V0`` are
    in meV.
    """

    indices, vectors = generate_g_vectors(Gcut, LM, lattice_type=lattice_type)
    dim = plane_wave_dimension(Gcut)
    matrix = np.zeros((dim, dim), dtype=complex)
    identity = np.eye(2, dtype=complex)

    for row, row_index in enumerate(indices):
        row_slice = _block_slice(row)
        kg = np.array([kx, ky], dtype=float) + vectors[row]
        matrix[row_slice, row_slice] += bhz_block(float(kg[0]), float(kg[1]), params)
        for col, col_index in enumerate(indices):
            potential = scalar_potential_fourier(
                (row_index[0] - col_index[0], row_index[1] - col_index[1]),
                V0,
                potential_type=potential_type,
                phi=phi,
            )
            if potential != 0.0j:
                matrix[row_slice, _block_slice(col)] += potential * identity

    return matrix


def diagonalize_plane_wave_hamiltonian(
    kx: float,
    ky: float,
    params: ContinuumBHZParams,
    LM: float,
    Gcut: int,
    V0: float,
    lattice_type: str = "square",
    potential_type: str = "square_one_shell",
    phi: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted eigenpairs for a continuum plane-wave Hamiltonian."""

    values, vectors = np.linalg.eigh(
        plane_wave_hamiltonian(
            kx,
            ky,
            params,
            LM,
            Gcut,
            V0,
            lattice_type=lattice_type,
            potential_type=potential_type,
            phi=phi,
        )
    )
    order = np.argsort(values)
    return values[order], vectors[:, order]


def folded_bhz_eigenvalues(
    kx: float,
    ky: float,
    params: ContinuumBHZParams,
    LM: float,
    Gcut: int,
    lattice_type: str = "square",
) -> np.ndarray:
    """Return sorted uncoupled folded continuum-BHZ eigenvalues for ``V0=0``."""

    _indices, vectors = generate_g_vectors(Gcut, LM, lattice_type=lattice_type)
    values = [bhz_block_eigenvalues(float(kx + gx), float(ky + gy), params) for gx, gy in vectors]
    return np.sort(np.concatenate(values))


def uniform_moire_bz_mesh(Nk: int, LM: float, lattice_type: str = "square") -> np.ndarray:
    """Return an ``Nk x Nk`` centered parallelogram moire-BZ mesh."""

    if Nk <= 0:
        raise ValueError(f"Nk must be positive, got {Nk}.")
    g1, g2 = moire_reciprocal_vectors(LM, lattice_type=lattice_type)
    fractions = (np.arange(Nk, dtype=float) + 0.5) / Nk - 0.5
    return np.asarray([[fx * g1 + fy * g2 for fy in fractions] for fx in fractions], dtype=float)


def calculate_minibands(
    Nk: int,
    params: ContinuumBHZParams,
    LM: float,
    Gcut: int,
    V0: float,
    lattice_type: str = "square",
    potential_type: str = "square_one_shell",
    phi: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a uniform moire-BZ mesh and miniband energies."""

    mesh = uniform_moire_bz_mesh(Nk, LM, lattice_type=lattice_type)
    bands = np.empty((Nk, Nk, plane_wave_dimension(Gcut)), dtype=float)
    for ix in range(Nk):
        for iy in range(Nk):
            kx, ky = mesh[ix, iy]
            bands[ix, iy] = diagonalize_plane_wave_hamiltonian(
                float(kx),
                float(ky),
                params,
                LM,
                Gcut,
                V0,
                lattice_type=lattice_type,
                potential_type=potential_type,
                phi=phi,
            )[0]
    return mesh, bands


def miniband_metrics(bands: np.ndarray) -> dict[str, np.ndarray]:
    """Return bandwidths and nearest-neighbor isolation gaps for minibands."""

    if bands.ndim < 2:
        raise ValueError(f"Expected at least two band dimensions, got {bands.shape}.")
    flat = bands.reshape(-1, bands.shape[-1])
    band_min = np.min(flat, axis=0)
    band_max = np.max(flat, axis=0)
    bandwidth = band_max - band_min
    gaps = np.full(bands.shape[-1], np.nan, dtype=float)
    for band in range(bands.shape[-1]):
        candidates = []
        if band > 0:
            candidates.append(band_min[band] - band_max[band - 1])
        if band + 1 < bands.shape[-1]:
            candidates.append(band_min[band + 1] - band_max[band])
        if candidates:
            gaps[band] = min(candidates)
    return {"band_min": band_min, "band_max": band_max, "bandwidth": bandwidth, "gap": gaps}


def square_mbz_path(LM: float, points_per_segment: int = 51) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return Gamma-X-M-Gamma path through the square moire BZ."""

    if points_per_segment <= 0:
        raise ValueError("points_per_segment must be positive")
    g1, g2 = square_moire_reciprocal_vectors(LM)
    nodes = [
        np.array([0.0, 0.0]),
        0.5 * g1,
        0.5 * (g1 + g2),
        np.array([0.0, 0.0]),
    ]
    segments = []
    ticks = [0]
    for start, end in zip(nodes[:-1], nodes[1:]):
        segment = np.linspace(start, end, points_per_segment, endpoint=False)
        segments.append(segment)
        ticks.append(ticks[-1] + len(segment))
    momenta = np.vstack([*segments, nodes[-1][None, :]])
    distances = np.zeros(len(momenta), dtype=float)
    distances[1:] = np.cumsum(np.linalg.norm(np.diff(momenta, axis=0), axis=1))
    return momenta, distances, ticks


def triangular_mbz_path(LM: float, points_per_segment: int = 51) -> tuple[np.ndarray, np.ndarray, list[int], list[str]]:
    """Return Gamma-K-M-Gamma path for the triangular reciprocal convention."""

    if points_per_segment <= 0:
        raise ValueError("points_per_segment must be positive")
    b1, b2 = moire_reciprocal_vectors(LM, lattice_type="triangular")
    nodes = [
        np.array([0.0, 0.0]),
        (b1 + b2) / 3.0,
        b1 / 2.0,
        np.array([0.0, 0.0]),
    ]
    segments = []
    ticks = [0]
    for start, end in zip(nodes[:-1], nodes[1:]):
        segment = np.linspace(start, end, points_per_segment, endpoint=False)
        segments.append(segment)
        ticks.append(ticks[-1] + len(segment))
    momenta = np.vstack([*segments, nodes[-1][None, :]])
    distances = np.zeros(len(momenta), dtype=float)
    distances[1:] = np.cumsum(np.linalg.norm(np.diff(momenta, axis=0), axis=1))
    return momenta, distances, ticks, [r"$\Gamma$", "K", "M", r"$\Gamma$"]


def diagonalize_path(
    momenta: Sequence[Sequence[float]],
    params: ContinuumBHZParams,
    LM: float,
    Gcut: int,
    V0: float,
    lattice_type: str = "square",
    potential_type: str = "square_one_shell",
    phi: float = 0.0,
) -> np.ndarray:
    """Return miniband energies along a supplied momentum path."""

    return np.asarray(
        [
            diagonalize_plane_wave_hamiltonian(
                float(kx),
                float(ky),
                params,
                LM,
                Gcut,
                V0,
                lattice_type=lattice_type,
                potential_type=potential_type,
                phi=phi,
            )[0]
            for kx, ky in momenta
        ],
        dtype=float,
    )


def _block_slice(block: int) -> slice:
    start = 2 * block
    return slice(start, start + 2)
