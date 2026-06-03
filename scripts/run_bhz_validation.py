"""Validate the spin-conserved BHZ model built from QWZ blocks."""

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

from bhzmoire.bhz import h_down, h_up, lower_band_vector_down, lower_band_vector_up  # noqa: E402
from bhzmoire.topology import fhs_chern_number  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

M_VALIDATION = -1.0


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
    distances[1:] = np.cumsum(np.linalg.norm(np.diff(momenta, axis=0), axis=1))
    return momenta, distances, tick_indices


def block_spectrum(momenta: np.ndarray, mass: float) -> tuple[np.ndarray, np.ndarray]:
    """Return spin-up and spin-down block eigenvalues along a path."""

    up_bands = np.array([np.linalg.eigvalsh(h_up(kx, ky, mass)) for kx, ky in momenta])
    down_bands = np.array([np.linalg.eigvalsh(h_down(kx, ky, mass)) for kx, ky in momenta])
    return up_bands, down_bands


def spin_cherns(mass: float, nk: int = 41) -> tuple[float, float]:
    """Return spin-up and spin-down lower-band FHS Chern numbers."""

    chern_up = fhs_chern_number(lambda kx, ky: lower_band_vector_up(kx, ky, mass), nk=nk)
    chern_down = fhs_chern_number(lambda kx, ky: lower_band_vector_down(kx, ky, mass), nk=nk)
    return chern_up, chern_down


def save_validation_data(
    path: Path,
    momenta: np.ndarray,
    distances: np.ndarray,
    tick_indices: list[int],
    up_bands: np.ndarray,
    down_bands: np.ndarray,
    chern_up: float,
    chern_down: float,
) -> None:
    """Write BHZ validation results to an HDF5 file."""

    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "spin-conserved BHZ"
        handle.attrs["mass"] = M_VALIDATION
        handle.attrs["path"] = "Gamma-X-M-Gamma"
        handle.create_dataset("path/momenta", data=momenta)
        handle.create_dataset("path/distance", data=distances)
        handle.create_dataset("path/tick_indices", data=np.array(tick_indices, dtype=int))
        handle.create_dataset("bands/spin_up_m_minus1", data=up_bands)
        handle.create_dataset("bands/spin_down_m_minus1", data=down_bands)
        handle.create_dataset("chern/spin_labels", data=np.array([b"up", b"down"]))
        handle.create_dataset("chern/lower_band", data=np.array([chern_up, chern_down]))
        handle.create_dataset("chern/total_charge", data=np.array(chern_up + chern_down))


def save_blocks_plot(
    figure_dir: Path,
    distances: np.ndarray,
    tick_indices: list[int],
    up_bands: np.ndarray,
    down_bands: np.ndarray,
) -> None:
    """Save the spin-resolved block band structure as PDF and PNG."""

    fig, ax = plt.subplots(figsize=(5.2, 3.5), constrained_layout=True)
    ax.plot(distances, up_bands[:, 0], color="tab:blue", lw=1.8, label="up lower")
    ax.plot(distances, up_bands[:, 1], color="tab:red", lw=1.8, label="up upper")
    ax.plot(distances, down_bands[:, 0], color="tab:blue", lw=1.2, ls="--", label="down lower")
    ax.plot(distances, down_bands[:, 1], color="tab:red", lw=1.2, ls="--", label="down upper")
    ax.axhline(0.0, color="0.35", lw=0.8, ls=":")
    for index in tick_indices:
        ax.axvline(distances[index], color="0.75", lw=0.8)
    ax.set_xlim(distances[0], distances[-1])
    ax.set_xticks([distances[index] for index in tick_indices])
    ax.set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])
    ax.set_ylabel("Energy")
    ax.set_title("BHZ spin blocks, m = -1")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    for suffix in ("pdf", "png"):
        fig.savefig(figure_dir / f"bhz_blocks_m_minus1.{suffix}", dpi=200)
    plt.close(fig)


def save_spin_chern_plot(figure_dir: Path, chern_up: float, chern_down: float) -> None:
    """Save the spin-resolved Chern numbers as PDF and PNG."""

    labels = ["up", "down", "total"]
    values = np.array([chern_up, chern_down, chern_up + chern_down], dtype=float)
    colors = ["tab:blue", "tab:red", "0.55"]

    fig, ax = plt.subplots(figsize=(4.2, 3.2), constrained_layout=True)
    ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.8)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_ylabel("Lower-band Chern number")
    ax.set_title("BHZ spin Chern numbers, m = -1")
    ax.set_ylim(-1.25, 1.25)
    for index, value in enumerate(values):
        va = "bottom" if value >= 0 else "top"
        offset = 0.05 if value >= 0 else -0.05
        ax.text(index, value + offset, f"{value:.0f}", ha="center", va=va, fontsize=9)
    for suffix in ("pdf", "png"):
        fig.savefig(figure_dir / f"bhz_spin_chern_m_minus1.{suffix}", dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the BHZ validation workflow."""

    data_dir, figure_dir = ensure_output_dirs()
    momenta, distances, tick_indices = gamma_x_m_gamma_path()
    up_bands, down_bands = block_spectrum(momenta, M_VALIDATION)
    chern_up, chern_down = spin_cherns(M_VALIDATION)

    save_validation_data(
        data_dir / "bhz_validation.h5",
        momenta,
        distances,
        tick_indices,
        up_bands,
        down_bands,
        chern_up,
        chern_down,
    )
    save_blocks_plot(figure_dir, distances, tick_indices, up_bands, down_bands)
    save_spin_chern_plot(figure_dir, chern_up, chern_down)

    print(f"spin up C={chern_up:+.12f}")
    print(f"spin down C={chern_down:+.12f}")
    print(f"charge C={chern_up + chern_down:+.12f}")


if __name__ == "__main__":
    main()
