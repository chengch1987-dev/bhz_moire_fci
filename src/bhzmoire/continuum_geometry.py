"""Topology and quantum-geometry diagnostics for continuum BHZ minibands."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bhzmoire.continuum_bhz import ContinuumBHZParams
from bhzmoire.continuum_plane_wave import (
    diagonalize_plane_wave_hamiltonian,
    plane_wave_dimension,
    square_moire_reciprocal_vectors,
    uniform_moire_bz_mesh,
)


@dataclass(frozen=True)
class ContinuumMinibandMesh:
    """Eigenpairs on an ``Nk x Nk`` periodic square moire-BZ mesh."""

    momenta: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray


def diagonalize_miniband_mesh(
    Nk: int,
    params: ContinuumBHZParams,
    LM: float,
    Gcut: int,
    V0: float,
    lattice_type: str = "square",
    potential_type: str = "square_one_shell",
    phi: float = 0.0,
) -> ContinuumMinibandMesh:
    """Return plane-wave miniband eigenpairs on a uniform moire-BZ mesh."""

    mesh = uniform_moire_bz_mesh(Nk, LM, lattice_type=lattice_type)
    dim = plane_wave_dimension(Gcut)
    eigenvalues = np.empty((Nk, Nk, dim), dtype=float)
    eigenvectors = np.empty((Nk, Nk, dim, dim), dtype=complex)
    for ix in range(Nk):
        for iy in range(Nk):
            kx, ky = mesh[ix, iy]
            values, vectors = diagonalize_plane_wave_hamiltonian(
                float(kx),
                float(ky),
                params,
                LM,
                Gcut,
                V0,
                lattice_type=lattice_type,
                potential_type=potential_type,
                phi=phi,
            )
            eigenvalues[ix, iy] = values
            eigenvectors[ix, iy] = vectors
    return ContinuumMinibandMesh(momenta=mesh, eigenvalues=eigenvalues, eigenvectors=eigenvectors)


def fhs_chern_from_band_vectors(vectors: np.ndarray, min_overlap: float = 1e-14) -> tuple[float, np.ndarray]:
    """Return FHS Chern number and plaquette Berry phases for one isolated band.

    ``vectors`` has shape ``(Nk, Nk, dim)``. The calculation uses periodic links
    on the sampled moire BZ and is invariant under local U(1) gauge rotations.
    """

    vectors = _normalized_band_vectors(vectors)
    nkx, nky, _dim = vectors.shape
    link_x = np.empty((nkx, nky), dtype=complex)
    link_y = np.empty((nkx, nky), dtype=complex)
    for ix in range(nkx):
        for iy in range(nky):
            ox = np.vdot(vectors[ix, iy], vectors[(ix + 1) % nkx, iy])
            oy = np.vdot(vectors[ix, iy], vectors[ix, (iy + 1) % nky])
            if abs(ox) < min_overlap or abs(oy) < min_overlap:
                raise ValueError("FHS link overlap is too small for a stable isolated-band Chern calculation.")
            link_x[ix, iy] = ox / abs(ox)
            link_y[ix, iy] = oy / abs(oy)

    phases = np.empty((nkx, nky), dtype=float)
    for ix in range(nkx):
        for iy in range(nky):
            plaquette = (
                link_x[ix, iy]
                * link_y[(ix + 1) % nkx, iy]
                * np.conj(link_x[ix, (iy + 1) % nky])
                * np.conj(link_y[ix, iy])
            )
            phases[ix, iy] = float(np.angle(plaquette))
    return float(np.sum(phases) / (2.0 * np.pi)), phases


def projector_mesh_from_band_vectors(vectors: np.ndarray) -> np.ndarray:
    """Return rank-one projectors for band vectors with shape ``(Nk,Nk,dim)``."""

    vectors = _normalized_band_vectors(vectors)
    return vectors[..., :, None] * vectors[..., None, :].conj()


def quantum_geometry_from_band_vectors(vectors: np.ndarray, LM: float) -> dict[str, np.ndarray | float]:
    """Return Berry curvature, metric trace, and ideal-band violation sheets."""

    _chern, phases = fhs_chern_from_band_vectors(vectors)
    projectors = projector_mesh_from_band_vectors(vectors)
    nkx, nky = projectors.shape[:2]
    g1, g2 = square_moire_reciprocal_vectors(LM)
    dkx = float(np.linalg.norm(g1) / nkx)
    dky = float(np.linalg.norm(g2) / nky)
    plaquette_area = dkx * dky

    metric_x = np.empty((nkx, nky), dtype=float)
    metric_y = np.empty((nkx, nky), dtype=float)
    for ix in range(nkx):
        for iy in range(nky):
            px = projectors[ix, iy]
            metric_x[ix, iy] = 0.5 * float(
                np.trace((projectors[(ix + 1) % nkx, iy] - px) @ (projectors[(ix + 1) % nkx, iy] - px)).real
            ) / (dkx * dkx)
            metric_y[ix, iy] = 0.5 * float(
                np.trace((projectors[ix, (iy + 1) % nky] - px) @ (projectors[ix, (iy + 1) % nky] - px)).real
            ) / (dky * dky)

    berry_curvature = phases / plaquette_area
    metric_trace = metric_x + metric_y
    ideal_violation = metric_trace - np.abs(berry_curvature)
    return {
        "berry_phase": phases,
        "berry_curvature": berry_curvature,
        "metric_trace": metric_trace,
        "ideal_violation": ideal_violation,
    }


def boundary_geometry_diagnostics(metric_trace: np.ndarray, ideal_violation: np.ndarray) -> dict[str, float | bool]:
    """Return max geometry diagnostics split by periodic-boundary links.

    The finite-difference geometry sheets store forward links from each mesh
    point. Entries with ``ix=Nk-1`` or ``iy=Nk-1`` include the periodic boundary
    link in at least one direction. The remaining ``(Nk-1)x(Nk-1)`` block is
    treated as the interior for this diagnostic.
    """

    metric = np.asarray(metric_trace, dtype=float)
    ideal = np.asarray(ideal_violation, dtype=float)
    if metric.shape != ideal.shape or metric.ndim != 2:
        raise ValueError(f"Expected matching 2D sheets, got {metric.shape} and {ideal.shape}.")
    nkx, nky = metric.shape
    boundary_mask = np.zeros((nkx, nky), dtype=bool)
    boundary_mask[-1, :] = True
    boundary_mask[:, -1] = True
    interior_mask = ~boundary_mask

    def split_max(values: np.ndarray) -> tuple[float, float, float, bool]:
        max_value = float(np.max(values))
        boundary_max = float(np.max(values[boundary_mask]))
        interior_max = float(np.max(values[interior_mask])) if np.any(interior_mask) else float("nan")
        max_index = np.unravel_index(int(np.argmax(values)), values.shape)
        max_on_boundary = bool(boundary_mask[max_index])
        return max_value, boundary_max, interior_max, max_on_boundary

    metric_max, metric_boundary, metric_interior, metric_on_boundary = split_max(metric)
    ideal_max, ideal_boundary, ideal_interior, ideal_on_boundary = split_max(ideal)
    return {
        "max_metric_trace": metric_max,
        "boundary_max_metric_trace": metric_boundary,
        "interior_max_metric_trace": metric_interior,
        "max_metric_trace_on_boundary": metric_on_boundary,
        "max_ideal_violation": ideal_max,
        "boundary_max_ideal_violation": ideal_boundary,
        "interior_max_ideal_violation": ideal_interior,
        "max_ideal_violation_on_boundary": ideal_on_boundary,
    }


def band_gap_diagnostics(eigenvalues: np.ndarray, band: int) -> dict[str, float]:
    """Return bandwidth and neighboring direct/indirect gaps for one band."""

    if eigenvalues.ndim != 3:
        raise ValueError(f"Expected eigenvalues with shape (Nk,Nk,nband), got {eigenvalues.shape}.")
    nband = eigenvalues.shape[-1]
    if band < 0 or band >= nband:
        raise ValueError(f"Band index {band} is outside [0,{nband}).")

    values = eigenvalues.reshape(-1, nband)
    band_values = values[:, band]
    bandwidth = float(np.max(band_values) - np.min(band_values))
    direct_candidates: list[float] = []
    indirect_candidates: list[float] = []
    if band > 0:
        direct_candidates.append(float(np.min(values[:, band] - values[:, band - 1])))
        indirect_candidates.append(float(np.min(values[:, band]) - np.max(values[:, band - 1])))
    if band + 1 < nband:
        direct_candidates.append(float(np.min(values[:, band + 1] - values[:, band])))
        indirect_candidates.append(float(np.min(values[:, band + 1]) - np.max(values[:, band])))

    direct_gap = min(direct_candidates) if direct_candidates else float("nan")
    indirect_gap = min(indirect_candidates) if indirect_candidates else float("nan")
    flatness_ratio = indirect_gap / bandwidth if bandwidth > 0.0 and np.isfinite(indirect_gap) else float("inf")
    return {
        "band_min": float(np.min(band_values)),
        "band_max": float(np.max(band_values)),
        "bandwidth": bandwidth,
        "direct_gap": direct_gap,
        "indirect_gap": indirect_gap,
        "flatness_ratio": float(flatness_ratio),
    }


def miniband_topology_geometry_diagnostics(
    mesh: ContinuumMinibandMesh,
    band: int,
    LM: float,
) -> dict[str, np.ndarray | float]:
    """Return scalar and sheet diagnostics for one plane-wave miniband."""

    vectors = mesh.eigenvectors[:, :, :, band]
    chern, phases = fhs_chern_from_band_vectors(vectors)
    geometry = quantum_geometry_from_band_vectors(vectors, LM)
    curvature = geometry["berry_curvature"]
    metric = geometry["metric_trace"]
    violation = geometry["ideal_violation"]
    gaps = band_gap_diagnostics(mesh.eigenvalues, band)
    curvature_mean = float(np.mean(curvature))
    curvature_std = float(np.std(curvature))
    curvature_rel = curvature_std / abs(curvature_mean) if abs(curvature_mean) > 1e-14 else float("inf")
    boundary_diagnostics = boundary_geometry_diagnostics(metric, violation)
    return {
        **gaps,
        **boundary_diagnostics,
        "chern": chern,
        "chern_nearest_integer": float(np.rint(chern)),
        "chern_deviation": float(chern - np.rint(chern)),
        "berry_phase": phases,
        "berry_curvature": curvature,
        "berry_curvature_mean": curvature_mean,
        "berry_curvature_std": curvature_std,
        "berry_curvature_rel_fluctuation": float(curvature_rel),
        "metric_trace": metric,
        "metric_trace_mean": float(np.mean(metric)),
        "ideal_violation": violation,
        "ideal_violation_mean": float(np.mean(violation)),
        "ideal_violation_max": float(np.max(violation)),
    }


def _normalized_band_vectors(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=complex)
    if vectors.ndim != 3:
        raise ValueError(f"Expected band vectors with shape (Nk,Nk,dim), got {vectors.shape}.")
    norms = np.linalg.norm(vectors, axis=-1)
    if np.any(norms == 0.0):
        raise ValueError("Band vector with zero norm encountered.")
    return vectors / norms[..., None]
