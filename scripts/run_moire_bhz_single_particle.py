"""Run noninteracting square-moire BHZ miniband calculations."""

from __future__ import annotations

import argparse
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

from bhzmoire.bhz import h_bhz, h_up  # noqa: E402
from bhzmoire.plane_wave import (  # noqa: E402
    diagonalize_path,
    diagonalize_uniform_mesh,
    max_adjacent_pair_splitting,
    miniband_metrics,
    pair_miniband_metrics,
    square_mbz_path,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Return command-line arguments for the moire BHZ calculation."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=float, default=-1.0, help="QWZ/BHZ mass parameter.")
    parser.add_argument("--v0", type=float, default=0.1, help="Scalar superlattice Fourier amplitude.")
    parser.add_argument("--aM", type=float, default=1.0, help="Square moire period.")
    parser.add_argument("--cutoff", type=int, default=2, help="Square G cutoff.")
    parser.add_argument("--nk", type=int, default=15, help="Uniform mBZ mesh size.")
    parser.add_argument(
        "--spin-block",
        choices=("full", "up"),
        default="full",
        help="Primary plotting mode: full BHZ or the 2x2 spin-up block.",
    )
    parser.add_argument(
        "--path-points",
        type=int,
        default=101,
        help="Number of points per high-symmetry path segment.",
    )
    parser.add_argument("--report-bands", type=int, default=12, help="Number of minibands to report.")
    return parser.parse_args()


def ensure_output_dirs() -> tuple[Path, Path]:
    """Create and return output directories."""

    data_dir = REPO_ROOT / "data" / "processed"
    figure_dir = REPO_ROOT / "figures" / "single_particle"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    return data_dir, figure_dir


def save_data(
    output_path: Path,
    args: argparse.Namespace,
    path_momenta: np.ndarray,
    path_distances: np.ndarray,
    tick_indices: list[int],
    path_bands: np.ndarray,
    mesh: np.ndarray,
    mesh_bands: np.ndarray,
    individual_metrics: dict[str, np.ndarray],
    pair_metrics: dict[str, np.ndarray],
    spin_path_bands: np.ndarray,
    spin_mesh_bands: np.ndarray,
    spin_metrics: dict[str, np.ndarray],
    max_pair_splitting: float,
) -> None:
    """Write miniband calculation outputs to HDF5."""

    with h5py.File(output_path, "w") as handle:
        handle.attrs["model"] = "square moire BHZ"
        handle.attrs["m"] = args.m
        handle.attrs["v0"] = args.v0
        handle.attrs["aM"] = args.aM
        handle.attrs["cutoff"] = args.cutoff
        handle.attrs["nk"] = args.nk
        handle.attrs["primary_mode"] = args.spin_block
        handle.attrs["max_pair_splitting"] = max_pair_splitting
        handle.create_dataset("path/momenta", data=path_momenta)
        handle.create_dataset("path/distance", data=path_distances)
        handle.create_dataset("path/tick_indices", data=np.array(tick_indices, dtype=int))
        handle.create_dataset("full_bhz/path/bands", data=path_bands)
        handle.create_dataset("mesh/momenta", data=mesh)
        handle.create_dataset("full_bhz/mesh/bands", data=mesh_bands)
        handle.create_dataset("full_bhz/metrics/individual/bandwidth", data=individual_metrics["bandwidth"])
        handle.create_dataset("full_bhz/metrics/individual/gap", data=individual_metrics["gap"])
        handle.create_dataset("full_bhz/metrics/individual/flatness", data=individual_metrics["flatness"])
        handle.create_dataset("full_bhz/metrics/pair/bandwidth", data=pair_metrics["bandwidth"])
        handle.create_dataset("full_bhz/metrics/pair/gap", data=pair_metrics["gap"])
        handle.create_dataset("full_bhz/metrics/pair/flatness", data=pair_metrics["flatness"])
        handle.create_dataset("spin_up/path/bands", data=spin_path_bands)
        handle.create_dataset("spin_up/mesh/bands", data=spin_mesh_bands)
        handle.create_dataset("spin_up/metrics/bandwidth", data=spin_metrics["bandwidth"])
        handle.create_dataset("spin_up/metrics/gap", data=spin_metrics["gap"])
        handle.create_dataset("spin_up/metrics/flatness", data=spin_metrics["flatness"])


def save_bands_plot(
    figure_dir: Path,
    filename_base: str,
    distances: np.ndarray,
    tick_indices: list[int],
    path_bands: np.ndarray,
    title: str,
) -> None:
    """Save high-symmetry path minibands as PDF and PNG."""

    fig, ax = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
    for band in range(path_bands.shape[1]):
        ax.plot(distances, path_bands[:, band], color="0.25", lw=0.7, alpha=0.55)
    for index in tick_indices:
        ax.axvline(distances[index], color="0.75", lw=0.8)
    ax.axhline(0.0, color="0.35", lw=0.8, ls=":")
    ax.set_xlim(distances[0], distances[-1])
    ax.set_xticks([distances[index] for index in tick_indices])
    ax.set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])
    ax.set_ylabel("Energy")
    ax.set_title(title)
    for suffix in ("pdf", "png"):
        fig.savefig(figure_dir / f"{filename_base}.{suffix}", dpi=200)
    plt.close(fig)


def save_metrics_plot(
    figure_dir: Path,
    filename_base: str,
    metrics: dict[str, np.ndarray],
    report_bands: int,
    title: str,
    xlabel: str = "Band index",
) -> None:
    """Save bandwidth, gap, and flatness summary for selected minibands."""

    count = min(report_bands, len(metrics["bandwidth"]))
    bands = np.arange(count)

    fig, axes = plt.subplots(3, 1, figsize=(5.4, 6.0), constrained_layout=True, sharex=True)
    axes[0].bar(bands, metrics["bandwidth"][:count], color="tab:blue", edgecolor="black", lw=0.5)
    axes[1].bar(bands, metrics["gap"][:count], color="tab:green", edgecolor="black", lw=0.5)
    axes[2].bar(bands, metrics["flatness"][:count], color="tab:purple", edgecolor="black", lw=0.5)

    axes[0].set_ylabel("W")
    axes[1].set_ylabel(r"$\Delta$")
    axes[2].set_ylabel(r"$\Delta/W$")
    axes[2].set_xlabel(xlabel)
    axes[0].set_title(title)
    axes[2].set_xticks(bands)
    for ax in axes:
        ax.axhline(0.0, color="black", lw=0.7)
    for suffix in ("pdf", "png"):
        fig.savefig(figure_dir / f"{filename_base}.{suffix}", dpi=200)
    plt.close(fig)


def write_flatness_table(
    path: Path,
    individual_metrics: dict[str, np.ndarray],
    pair_metrics: dict[str, np.ndarray],
    spin_metrics: dict[str, np.ndarray],
    report_bands: int,
) -> None:
    """Write a text table of miniband diagnostics."""

    lines = []
    _append_metric_section(lines, "full_bhz_individual", "band", individual_metrics, report_bands)
    _append_metric_section(lines, "full_bhz_pairs", "pair", pair_metrics, report_bands)
    _append_metric_section(lines, "spin_up_individual", "band", spin_metrics, report_bands)
    path.write_text("".join(lines), encoding="ascii")


def _append_metric_section(
    lines: list[str],
    title: str,
    index_name: str,
    metrics: dict[str, np.ndarray],
    report_bands: int,
) -> None:
    """Append one metric section to a text table."""

    count = min(report_bands, len(metrics["bandwidth"]))
    lines.append(f"[{title}]\n")
    lines.append(f"{index_name} bandwidth gap flatness\n")
    for band in range(count):
        lines.append(
            f"{band:4d} "
            f"{metrics['bandwidth'][band]: .12e} "
            f"{metrics['gap'][band]: .12e} "
            f"{metrics['flatness'][band]: .12e}\n"
        )
    lines.append("\n")


def best_candidate_lines(
    metrics: dict[str, np.ndarray],
    report_bands: int,
    *,
    label: str,
) -> list[str]:
    """Return formatted lines for the best finite-flatness minibands."""

    count = min(report_bands, len(metrics["bandwidth"]))
    flatness = metrics["flatness"][:count]
    valid = np.where(np.isfinite(flatness) & (metrics["gap"][:count] > 0.0))[0]
    if len(valid) == 0:
        return [f"{label}: no isolated candidates in the reported window."]
    order = valid[np.argsort(flatness[valid])[::-1]]
    lines = []
    for band in order[:5]:
        lines.append(
            f"{label} {band}: W={metrics['bandwidth'][band]:.6e}, "
            f"Delta={metrics['gap'][band]:.6e}, Delta/W={metrics['flatness'][band]:.6e}"
        )
    return lines


def primary_bands_for_mode(args: argparse.Namespace, full_bands: np.ndarray, spin_bands: np.ndarray) -> tuple[np.ndarray, str]:
    """Return path bands and title for the requested primary mode."""

    if args.spin_block == "up":
        return spin_bands, "Square-moire BHZ spin-up minibands"
    return full_bands, "Square-moire BHZ minibands"


def main() -> None:
    """Run the noninteracting moire BHZ single-particle workflow."""

    args = parse_args()
    data_dir, figure_dir = ensure_output_dirs()
    path_momenta, path_distances, tick_indices = square_mbz_path(args.aM, args.path_points)
    path_bands = diagonalize_path(
        path_momenta,
        args.m,
        args.aM,
        args.cutoff,
        args.v0,
        internal_hamiltonian=h_bhz,
        n_internal=4,
    )
    mesh, mesh_bands = diagonalize_uniform_mesh(
        args.nk,
        args.m,
        args.aM,
        args.cutoff,
        args.v0,
        internal_hamiltonian=h_bhz,
        n_internal=4,
    )
    spin_path_bands = diagonalize_path(
        path_momenta,
        args.m,
        args.aM,
        args.cutoff,
        args.v0,
        internal_hamiltonian=h_up,
        n_internal=2,
    )
    _, spin_mesh_bands = diagonalize_uniform_mesh(
        args.nk,
        args.m,
        args.aM,
        args.cutoff,
        args.v0,
        internal_hamiltonian=h_up,
        n_internal=2,
    )
    individual_metrics = miniband_metrics(mesh_bands)
    pair_metrics = pair_miniband_metrics(mesh_bands)
    spin_metrics = miniband_metrics(spin_mesh_bands)
    max_pair_splitting = max_adjacent_pair_splitting(mesh_bands)

    save_data(
        data_dir / "moire_bhz_single_particle.h5",
        args,
        path_momenta,
        path_distances,
        tick_indices,
        path_bands,
        mesh,
        mesh_bands,
        individual_metrics,
        pair_metrics,
        spin_path_bands,
        spin_mesh_bands,
        spin_metrics,
        max_pair_splitting,
    )
    primary_bands, primary_title = primary_bands_for_mode(args, path_bands, spin_path_bands)
    save_bands_plot(
        figure_dir,
        "moire_bhz_bands",
        path_distances,
        tick_indices,
        primary_bands,
        primary_title,
    )
    save_bands_plot(
        figure_dir,
        "moire_bhz_spin_up_bands",
        path_distances,
        tick_indices,
        spin_path_bands,
        "Square-moire BHZ spin-up minibands",
    )
    save_metrics_plot(
        figure_dir,
        "moire_bhz_bandwidth_gap_flatness",
        individual_metrics,
        args.report_bands,
        "Full BHZ individual-band diagnostics",
    )
    save_metrics_plot(
        figure_dir,
        "moire_bhz_pair_bandwidth_gap_flatness",
        pair_metrics,
        args.report_bands,
        "Full BHZ pair diagnostics",
        xlabel="Pair index",
    )
    save_metrics_plot(
        figure_dir,
        "moire_bhz_spin_up_bandwidth_gap_flatness",
        spin_metrics,
        args.report_bands,
        "Spin-up block miniband diagnostics",
    )
    write_flatness_table(
        figure_dir / "moire_bhz_flatness_table.txt",
        individual_metrics,
        pair_metrics,
        spin_metrics,
        args.report_bands,
    )

    print(
        f"m={args.m:+.6g}, V0={args.v0:+.6g}, aM={args.aM:.6g}, "
        f"cutoff={args.cutoff}, Nk={args.nk}, primary={args.spin_block}"
    )
    print(f"max pair splitting={max_pair_splitting:.6e}")
    for line in best_candidate_lines(individual_metrics, args.report_bands, label="individual band"):
        print(line)
    for line in best_candidate_lines(pair_metrics, args.report_bands, label="pair"):
        print(line)
    for line in best_candidate_lines(spin_metrics, args.report_bands, label="spin-up band"):
        print(line)


if __name__ == "__main__":
    main()
