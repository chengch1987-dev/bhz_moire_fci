#!/usr/bin/env python3
"""Validate the continuum BHZ plane-wave miniband implementation.

This is a code-validation run with placeholder continuum BHZ parameters. It is
not a reproduction of a specific material paper.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bhzmoire.continuum_bhz import ContinuumBHZParams
from bhzmoire.continuum_plane_wave import (
    calculate_minibands,
    diagonalize_path,
    miniband_metrics,
    square_mbz_path,
)


PLACEHOLDER_PARAMS = ContinuumBHZParams(A=365.0, B=700.0, D=50.0, M=-10.0, C=0.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--LM", type=float, default=25.0)
    parser.add_argument("--V0", type=float, default=2.0)
    parser.add_argument("--Gcut", type=int, default=1)
    parser.add_argument("--Nk", type=int, default=5)
    parser.add_argument("--path-points", type=int, default=30)
    parser.add_argument("--csv", type=Path, default=Path("data/processed/continuum_bhz_placeholder_minibands.csv"))
    parser.add_argument("--figure", type=Path, default=Path("figures/single_particle/continuum_bhz_placeholder_bands.png"))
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


def plot_path_bands(path: Path, distances: np.ndarray, tick_indices: list[int], energies: np.ndarray, n_bands: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for band in range(min(n_bands, energies.shape[1])):
        ax.plot(distances, energies[:, band], color="tab:blue", lw=1.0)
    ax.set_xlabel("moire BZ path distance (1/nm)")
    ax.set_ylabel("energy (meV)")
    ax.set_title("Placeholder continuum BHZ minibands")
    ax.set_xticks([distances[idx] for idx in tick_indices])
    ax.set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])
    ax.grid(axis="y", color="0.85", lw=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    args = parse_args()
    mesh, bands = calculate_minibands(args.Nk, PLACEHOLDER_PARAMS, args.LM, args.Gcut, args.V0)
    del mesh
    metrics = miniband_metrics(bands)
    write_metrics_csv(args.csv, metrics)

    momenta, distances, ticks = square_mbz_path(args.LM, points_per_segment=args.path_points)
    path_energies = diagonalize_path(momenta, PLACEHOLDER_PARAMS, args.LM, args.Gcut, args.V0)
    plot_path_bands(args.figure, distances, ticks, path_energies)

    print("Continuum BHZ placeholder single-particle validation")
    print("These are placeholder parameters, not a material-paper reproduction.")
    print(f"params={PLACEHOLDER_PARAMS}")
    print(f"LM_nm={args.LM:g} V0_meV={args.V0:g} Gcut={args.Gcut} Nk={args.Nk}")
    print(f"wrote_csv={args.csv}")
    print(f"wrote_figure={args.figure}")
    print(f"wrote_figure_pdf={args.figure.with_suffix('.pdf')}")
    for band in range(min(6, len(metrics["bandwidth"]))):
        print(
            f"band {band}: bandwidth={metrics['bandwidth'][band]:.6g} meV "
            f"gap={metrics['gap'][band]:.6g} meV"
        )


if __name__ == "__main__":
    main()
