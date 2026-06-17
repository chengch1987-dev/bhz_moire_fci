"""Geometry diagnostics for exact spin-up QWZ supercell minibands."""

from __future__ import annotations

import numpy as np

from bhzmoire.supercell_topology import (
    SupercellBandMesh,
    fhs_chern_from_vectors,
    isolated_band_diagnostics,
    supercell_sewing_matrices,
)


def band_projector(vector: np.ndarray, min_norm: float = 1e-12) -> np.ndarray:
    """Return the rank-one projector ``|u><u|`` for a band eigenvector."""

    vec = np.asarray(vector, dtype=complex)
    if vec.ndim != 1:
        raise ValueError(f"Expected a one-dimensional eigenvector, got shape {vec.shape}.")
    norm = float(np.linalg.norm(vec))
    if norm < min_norm:
        raise ValueError(f"Eigenvector norm {norm:.3e} is below threshold {min_norm:.3e}.")
    vec = vec / norm
    return np.outer(vec, vec.conj())


def projector_mesh(vectors: np.ndarray) -> np.ndarray:
    """Return rank-one projectors for a vector mesh."""

    if vectors.ndim != 3:
        raise ValueError(f"Expected vector mesh with shape (nk, nk, dim), got {vectors.shape}.")
    normalized = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    return normalized[:, :, :, None] * normalized[:, :, None, :].conj()


def berry_curvature_density_grid(
    vectors: np.ndarray,
    a_m: int,
    *,
    min_overlap: float = 1e-12,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return sewn FHS Chern, curvature density grid, and plaquette phases."""

    sx, sy = supercell_sewing_matrices(a_m)
    chern, phases = fhs_chern_from_vectors(vectors, sx=sx, sy=sy, min_overlap=min_overlap)
    area = reduced_bz_plaquette_area(a_m, vectors.shape[0])
    return chern, phases / area, phases


def quantum_metric_trace_grid(vectors: np.ndarray, a_m: int, *, use_sewing: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``g_xx``, ``g_yy``, and ``Tr g`` on the reduced-BZ mesh.

    For neighboring rank-one projectors, ``0.5 Tr[(P'-P)^2]`` equals
    ``1 - |<u|u'>|^2``.  Wrapped links use the same adjoint sewing convention
    as the FHS boundary links.
    """

    if vectors.ndim != 3:
        raise ValueError(f"Expected vector mesh with shape (nk, nk, dim), got {vectors.shape}.")
    nk_x, nk_y, dim = vectors.shape
    if nk_x != nk_y:
        raise ValueError(f"Expected a square mesh, got {nk_x} x {nk_y}.")

    normalized = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    sx, sy = supercell_sewing_matrices(a_m) if use_sewing else (None, None)
    dk = reduced_bz_spacing(a_m, nk_x)
    g_xx = np.empty((nk_x, nk_y), dtype=float)
    g_yy = np.empty((nk_x, nk_y), dtype=float)

    for ix in range(nk_x):
        for iy in range(nk_y):
            vec = normalized[ix, iy]
            next_x = normalized[(ix + 1) % nk_x, iy]
            next_y = normalized[ix, (iy + 1) % nk_y]
            if use_sewing and ix + 1 == nk_x:
                next_x = sx.conj().T @ next_x
            if use_sewing and iy + 1 == nk_y:
                next_y = sy.conj().T @ next_y
            g_xx[ix, iy] = max(0.0, 1.0 - abs(np.vdot(vec, next_x)) ** 2) / (dk * dk)
            g_yy[ix, iy] = max(0.0, 1.0 - abs(np.vdot(vec, next_y)) ** 2) / (dk * dk)

    return g_xx, g_yy, g_xx + g_yy


def ideal_violation_grid(metric_trace: np.ndarray, berry_curvature: np.ndarray) -> np.ndarray:
    """Return ``T(k) = Tr g(k) - |Omega(k)|``."""

    return metric_trace - np.abs(berry_curvature)


def berry_curvature_statistics(berry_curvature: np.ndarray) -> dict[str, float]:
    """Return Berry-curvature mean, spread, relative spread, min, and max."""

    mean = float(np.mean(berry_curvature))
    std = float(np.std(berry_curvature))
    relative = std / abs(mean) if abs(mean) > 0.0 else np.inf
    return {
        "berry_mean": mean,
        "berry_std": std,
        "berry_relative_std": float(relative),
        "berry_min": float(np.min(berry_curvature)),
        "berry_max": float(np.max(berry_curvature)),
    }


def metric_statistics(
    metric_trace: np.ndarray,
    ideal_violation: np.ndarray,
    *,
    berry_mean: float,
    tolerance: float = 1e-8,
) -> dict[str, float]:
    """Return trace-metric and ideal-violation summary statistics."""

    metric_trace_mean = float(np.mean(metric_trace))
    ideal_violation_mean = float(np.mean(ideal_violation))
    ideal_violation_max = float(np.max(ideal_violation))
    scale = max(abs(float(berry_mean)), 1e-12)
    return {
        "metric_trace_mean": metric_trace_mean,
        "ideal_violation_mean": ideal_violation_mean,
        "ideal_violation_max": ideal_violation_max,
        "ideal_violation_fraction_below_tol": float(np.mean(ideal_violation < tolerance)),
        "mean_T_over_abs_mean_omega": ideal_violation_mean / scale,
        "max_T_over_abs_mean_omega": ideal_violation_max / scale,
        "mean_trace_g_over_abs_mean_omega": metric_trace_mean / scale,
    }


def geometry_quality_label(
    berry_relative_std: float,
    ideal_violation_mean: float,
    berry_mean: float,
) -> str:
    """Return a coarse geometry quality label."""

    scale = max(abs(berry_mean), 1e-12)
    relative_t = ideal_violation_mean / scale
    if berry_relative_std < 1.0 and relative_t < 0.5:
        return "good"
    if berry_relative_std < 2.5 and relative_t < 2.0:
        return "moderate"
    return "poor"


def reduced_bz_spacing(a_m: int, nk: int) -> float:
    """Return reduced-BZ mesh spacing along either square direction."""

    return 2.0 * np.pi / (a_m * nk)


def reduced_bz_plaquette_area(a_m: int, nk: int) -> float:
    """Return the area associated with one FHS plaquette."""

    spacing = reduced_bz_spacing(a_m, nk)
    return spacing * spacing


def supercell_band_geometry(mesh: SupercellBandMesh, a_m: int) -> dict[str, object]:
    """Return topology and geometry diagnostics for the target band in ``mesh``."""

    local_band = mesh.target_band - mesh.band_offset
    vectors = mesh.eigenvectors[:, :, local_band, :]
    chern, berry_curvature, berry_phases = berry_curvature_density_grid(vectors, a_m)
    g_xx, g_yy, metric_trace = quantum_metric_trace_grid(vectors, a_m)
    ideal_violation = ideal_violation_grid(metric_trace, berry_curvature)
    berry_stats = berry_curvature_statistics(berry_curvature)
    metric_stats = metric_statistics(
        metric_trace,
        ideal_violation,
        berry_mean=berry_stats["berry_mean"],
    )
    return {
        "chern": chern,
        "berry_curvature": berry_curvature,
        "berry_phase": berry_phases,
        "metric_xx": g_xx,
        "metric_yy": g_yy,
        "metric_trace": metric_trace,
        "ideal_violation": ideal_violation,
        "quality": geometry_quality_label(
            berry_stats["berry_relative_std"],
            metric_stats["ideal_violation_mean"],
            berry_stats["berry_mean"],
        ),
        **berry_stats,
        **metric_stats,
        **isolated_band_diagnostics(mesh),
    }
