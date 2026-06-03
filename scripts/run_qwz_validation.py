"""Validate the ordinary QWZ model and its spectral flattening."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import h5py

os.environ.setdefault("MPLCONFIGDIR", "/tmp/bhzmoire_mplconfig")

import matplotlib
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhzmoire.qzw import h_qwz, h_qwz_flat, lower_band_vector, lower_band_vector_flat  # noqa: E402
from bhzmoire.topology import fhs_chern_number  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

M_VALIDATION = -1.0
CHERN_MASSES = np.array([-3.0, -1.0, 1.0, 3.0])


def ensure_output_dirs() -> tuple[Path, Path]:
    """Create and return the processed-data and figure directories."""

    data_dir = REPO_ROOT / "data" / "processed"
    figure_dir = REPO_ROOT / "figures" / "single_particle"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, figure_dir


def gamma_x_m_gamma_path(points_per_segment: int = 121) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Return momenta, cumulative path distance, and high-symmetry tick indices."""

    labels = [
        np.array([0.0, 0.0]),
        np.array([np.pi, 0.0]),
        np.array([np.pi, np.pi]),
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
    steps = np.linalg.norm(np.diff(momenta, axis=0), axis=1)
    distances[1:] = np.cumsum(steps)
    return momenta, distances, tick_indices


def spectrum_along_path(momenta: np.ndarray, mass: float, *, flattened: bool) -> np.ndarray:
    """Compute two-band eigenvalues along a momentum path."""

    hamiltonian = h_qwz_flat if flattened else h_qwz
    return np.array([np.linalg.eigvalsh(hamiltonian(kx, ky, mass)) for kx, ky in momenta])


def compute_cherns(masses: np.ndarray, nk: int = 41, *, flattened: bool = False) -> np.ndarray:
    """Compute lower-band FHS Chern numbers for the requested masses."""

    eigenvector_fn = lower_band_vector_flat if flattened else lower_band_vector
    return np.array(
        [
            fhs_chern_number(lambda kx, ky, m=mass: eigenvector_fn(kx, ky, m), nk=nk)
            for mass in masses
        ],
        dtype=float,
    )


def save_validation_data(
    path: Path,
    momenta: np.ndarray,
    distances: np.ndarray,
    tick_indices: list[int],
    ordinary_bands: np.ndarray,
    flat_bands: np.ndarray,
    masses: np.ndarray,
    cherns: np.ndarray,
    flat_cherns: np.ndarray,
) -> None:
    """Write validation results to an HDF5 file."""

    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "QWZ"
        handle.attrs["band_mass"] = M_VALIDATION
        handle.attrs["path"] = "Gamma-X-M-Gamma"
        handle.create_dataset("path/momenta", data=momenta)
        handle.create_dataset("path/distance", data=distances)
        handle.create_dataset("path/tick_indices", data=np.array(tick_indices, dtype=int))
        handle.create_dataset("bands/ordinary_m_minus1", data=ordinary_bands)
        handle.create_dataset("bands/flat_m_minus1", data=flat_bands)
        handle.create_dataset("chern/masses", data=masses)
        handle.create_dataset("chern/lower_band", data=cherns)
        handle.create_dataset("chern/flat_lower_band", data=flat_cherns)


def save_band_plot(
    figure_dir: Path,
    filename_base: str,
    distances: np.ndarray,
    tick_indices: list[int],
    bands: np.ndarray,
    ylabel: str,
) -> None:
    """Save a two-band path spectrum as PDF and PNG."""

    fig, ax = plt.subplots(figsize=(5.0, 3.4), constrained_layout=True)
    ax.plot(distances, bands[:, 0], color="tab:blue", lw=1.8)
    ax.plot(distances, bands[:, 1], color="tab:red", lw=1.8)
    ax.axhline(0.0, color="0.35", lw=0.8, ls=":")
    for index in tick_indices:
        ax.axvline(distances[index], color="0.75", lw=0.8)
    ax.set_xlim(distances[0], distances[-1])
    ax.set_xticks([distances[index] for index in tick_indices])
    ax.set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])
    ax.set_ylabel(ylabel)
    ax.set_title("QWZ path spectrum, m = -1")
    for suffix in ("pdf", "png"):
        fig.savefig(figure_dir / f"{filename_base}.{suffix}", dpi=200)
    plt.close(fig)


def save_chern_plot(
    figure_dir: Path,
    filename_base: str,
    masses: np.ndarray,
    cherns: np.ndarray,
    title: str,
) -> None:
    """Save Chern number versus mass as PDF and PNG."""

    fig, ax = plt.subplots(figsize=(4.4, 3.2), constrained_layout=True)
    colors = ["0.55" if abs(chern) < 0.5 else "tab:green" for chern in cherns]
    ax.bar(masses, cherns, width=0.55, color=colors, edgecolor="black", linewidth=0.8)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(masses)
    ax.set_xlabel("m")
    ax.set_ylabel("Lower-band Chern number")
    ax.set_title(title)
    ax.set_ylim(-1.25, 1.25)
    for mass, chern in zip(masses, cherns):
        va = "bottom" if chern >= 0 else "top"
        offset = 0.05 if chern >= 0 else -0.05
        ax.text(mass, chern + offset, f"{chern:.0f}", ha="center", va=va, fontsize=9)
    for suffix in ("pdf", "png"):
        fig.savefig(figure_dir / f"{filename_base}.{suffix}", dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the QWZ validation workflow."""

    data_dir, figure_dir = ensure_output_dirs()
    momenta, distances, tick_indices = gamma_x_m_gamma_path()
    ordinary_bands = spectrum_along_path(momenta, M_VALIDATION, flattened=False)
    flat_bands = spectrum_along_path(momenta, M_VALIDATION, flattened=True)
    cherns = compute_cherns(CHERN_MASSES)
    flat_cherns = compute_cherns(CHERN_MASSES, flattened=True)

    save_validation_data(
        data_dir / "qwz_validation.h5",
        momenta,
        distances,
        tick_indices,
        ordinary_bands,
        flat_bands,
        CHERN_MASSES,
        cherns,
        flat_cherns,
    )
    save_band_plot(
        figure_dir,
        "qwz_band_m_minus1",
        distances,
        tick_indices,
        ordinary_bands,
        "Energy",
    )
    save_band_plot(
        figure_dir,
        "qwz_flat_band_m_minus1",
        distances,
        tick_indices,
        flat_bands,
        "Flattened energy",
    )
    save_chern_plot(figure_dir, "qwz_chern_vs_m", CHERN_MASSES, cherns, "QWZ FHS Chern number")
    save_chern_plot(
        figure_dir,
        "qwz_flat_chern_vs_m",
        CHERN_MASSES,
        flat_cherns,
        "Flattened QWZ FHS Chern number",
    )

    for mass, chern in zip(CHERN_MASSES, cherns):
        print(f"m={mass:+.0f}: C={chern:+.12f}")
    for mass, chern in zip(CHERN_MASSES, flat_cherns):
        print(f"flat m={mass:+.0f}: C={chern:+.12f}")


if __name__ == "__main__":
    main()
