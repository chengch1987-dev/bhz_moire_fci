#!/usr/bin/env python3
"""Validate triangular-lattice continuum BHZ plane-wave support.

This is a cheap geometry/code validation with placeholder BHZ parameters. It is
not a material model, not a production scan, and not an interaction calculation.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bhzmoire.continuum_params import get_continuum_bhz_preset
from bhzmoire.continuum_plane_wave import (
    calculate_minibands,
    diagonalize_path,
    miniband_metrics,
    triangular_mbz_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="placeholder_validation")
    parser.add_argument("--aM", type=float, default=25.0)
    parser.add_argument("--V0", type=float, default=2.0)
    parser.add_argument("--phi", type=float, default=0.0)
    parser.add_argument("--Gcut", type=int, default=2)
    parser.add_argument("--Nk", type=int, default=9)
    parser.add_argument("--path-points", type=int, default=30)
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/processed/triangular_continuum_bhz_placeholder.csv"),
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=Path("figures/single_particle/triangular_continuum_bhz_placeholder_bands.png"),
    )
    return parser.parse_args()


def write_metrics_csv(path: Path, metrics: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["band", "band_min_meV", "band_max_meV", "bandwidth_meV", "neighbor_gap_meV"])
        for band in range(len(metrics["bandwidth"])):
            writer.writerow(
                [
                    band,
                    f"{metrics['band_min'][band]:.17g}",
                    f"{metrics['band_max'][band]:.17g}",
                    f"{metrics['bandwidth'][band]:.17g}",
                    f"{metrics['gap'][band]:.17g}",
                ]
            )


def plot_path_bands(
    path: Path,
    distances: np.ndarray,
    tick_indices: list[int],
    tick_labels: list[str],
    energies: np.ndarray,
    n_bands: int = 12,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for band in range(min(n_bands, energies.shape[1])):
        ax.plot(distances, energies[:, band], color="tab:blue", lw=0.9)
    ax.set_xlabel("triangular mBZ path distance (1/nm)")
    ax.set_ylabel("energy (meV)")
    ax.set_title("Triangular placeholder continuum BHZ minibands")
    ax.set_xticks([distances[idx] for idx in tick_indices])
    ax.set_xticklabels(tick_labels)
    ax.grid(axis="y", color="0.85", lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    preset = get_continuum_bhz_preset(args.preset)
    mesh, bands = calculate_minibands(
        args.Nk,
        preset.params,
        args.aM,
        args.Gcut,
        args.V0,
        lattice_type="triangular",
        potential_type="triangular_one_shell",
        phi=args.phi,
    )
    del mesh
    metrics = miniband_metrics(bands)
    write_metrics_csv(args.csv, metrics)

    momenta, distances, ticks, tick_labels = triangular_mbz_path(args.aM, points_per_segment=args.path_points)
    path_energies = diagonalize_path(
        momenta,
        preset.params,
        args.aM,
        args.Gcut,
        args.V0,
        lattice_type="triangular",
        potential_type="triangular_one_shell",
        phi=args.phi,
    )
    plot_path_bands(args.figure, distances, ticks, tick_labels, path_energies)

    print("Triangular continuum BHZ placeholder validation")
    print("This is only a geometry/code validation with placeholder parameters, not a material claim.")
    print(f"params={preset.params}")
    print(f"aM_nm={args.aM:g} V0_meV={args.V0:g} phi={args.phi:g} Gcut={args.Gcut} Nk={args.Nk}")
    print(f"wrote_csv={args.csv}")
    print(f"wrote_figure={args.figure}")
    print(f"wrote_figure_pdf={args.figure.with_suffix('.pdf')}")
    for band in range(min(8, len(metrics["bandwidth"]))):
        print(
            f"band {band}: bandwidth={metrics['bandwidth'][band]:.6g} meV "
            f"gap={metrics['gap'][band]:.6g} meV"
        )


if __name__ == "__main__":
    main()
