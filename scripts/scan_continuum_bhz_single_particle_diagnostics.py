#!/usr/bin/env python3
"""Run placeholder continuum BHZ miniband topology/geometry diagnostics.

This is a code-validation scan with placeholder continuum BHZ parameters. It is
not a production material search and is not a reproduction of a specific paper.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bhzmoire.continuum_bhz import ContinuumBHZParams
from bhzmoire.continuum_geometry import diagonalize_miniband_mesh, miniband_topology_geometry_diagnostics
from bhzmoire.continuum_plane_wave import diagonalize_path, square_mbz_path


PLACEHOLDER_PARAMS = ContinuumBHZParams(A=365.0, B=700.0, D=50.0, M=-10.0, C=0.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--LM", type=float, default=25.0)
    parser.add_argument("--V0", type=float, default=2.0)
    parser.add_argument("--Gcut", type=int, default=1)
    parser.add_argument("--Nk", type=int, default=7)
    parser.add_argument("--path-points", type=int, default=30)
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("data/processed/continuum_bhz_placeholder_topology_geometry.csv"),
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("figures/single_particle/continuum_bhz_placeholder_topology_geometry"),
    )
    return parser.parse_args()


def write_summary_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "band",
        "chern",
        "chern_nearest_integer",
        "chern_deviation",
        "band_min_meV",
        "band_max_meV",
        "bandwidth_meV",
        "direct_gap_meV",
        "indirect_gap_meV",
        "flatness_ratio",
        "berry_curvature_mean",
        "berry_curvature_std",
        "berry_curvature_rel_fluctuation",
        "metric_trace_mean",
        "ideal_violation_mean",
        "ideal_violation_max",
    ]
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] if key == "band" else f"{row[key]:.17g}" for key in fieldnames})


def plot_path_bands(
    path_prefix: Path,
    distances: np.ndarray,
    tick_indices: list[int],
    energies: np.ndarray,
    n_bands: int = 10,
) -> list[Path]:
    path_prefix.parent.mkdir(parents=True, exist_ok=True)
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
    png = path_prefix.with_name(path_prefix.name + "_bands.png")
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=180)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def plot_heatmap(path_prefix: Path, suffix: str, title: str, values: np.ndarray) -> list[Path]:
    path_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    image = ax.imshow(values.T, origin="lower", aspect="equal", cmap="viridis")
    ax.set_xlabel(r"$k_1$ mesh index")
    ax.set_ylabel(r"$k_2$ mesh index")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.86)
    fig.tight_layout()
    png = path_prefix.with_name(path_prefix.name + f"_{suffix}.png")
    pdf = png.with_suffix(".pdf")
    fig.savefig(png, dpi=180)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def choose_best_band(rows: list[dict[str, float]]) -> int:
    candidates = [row for row in rows if row["bandwidth_meV"] > 0.0 and row["indirect_gap_meV"] > 0.0]
    if candidates:
        return int(max(candidates, key=lambda row: row["flatness_ratio"])["band"])
    return int(min(rows, key=lambda row: abs(row["chern_deviation"]))["band"])


def main() -> None:
    args = parse_args()
    mesh = diagonalize_miniband_mesh(args.Nk, PLACEHOLDER_PARAMS, args.LM, args.Gcut, args.V0)

    rows: list[dict[str, float]] = []
    diagnostics_by_band = {}
    for band in range(mesh.eigenvalues.shape[-1]):
        diagnostics = miniband_topology_geometry_diagnostics(mesh, band, args.LM)
        diagnostics_by_band[band] = diagnostics
        rows.append(
            {
                "band": band,
                "chern": float(diagnostics["chern"]),
                "chern_nearest_integer": float(diagnostics["chern_nearest_integer"]),
                "chern_deviation": float(diagnostics["chern_deviation"]),
                "band_min_meV": float(diagnostics["band_min"]),
                "band_max_meV": float(diagnostics["band_max"]),
                "bandwidth_meV": float(diagnostics["bandwidth"]),
                "direct_gap_meV": float(diagnostics["direct_gap"]),
                "indirect_gap_meV": float(diagnostics["indirect_gap"]),
                "flatness_ratio": float(diagnostics["flatness_ratio"]),
                "berry_curvature_mean": float(diagnostics["berry_curvature_mean"]),
                "berry_curvature_std": float(diagnostics["berry_curvature_std"]),
                "berry_curvature_rel_fluctuation": float(diagnostics["berry_curvature_rel_fluctuation"]),
                "metric_trace_mean": float(diagnostics["metric_trace_mean"]),
                "ideal_violation_mean": float(diagnostics["ideal_violation_mean"]),
                "ideal_violation_max": float(diagnostics["ideal_violation_max"]),
            }
        )
    write_summary_csv(args.summary_csv, rows)

    momenta, distances, ticks = square_mbz_path(args.LM, points_per_segment=args.path_points)
    path_energies = diagonalize_path(momenta, PLACEHOLDER_PARAMS, args.LM, args.Gcut, args.V0)
    figures = plot_path_bands(args.output_prefix, distances, ticks, path_energies)

    best_band = choose_best_band(rows)
    best = diagnostics_by_band[best_band]
    figures.extend(
        plot_heatmap(
            args.output_prefix,
            f"band{best_band}_berry_curvature",
            f"Band {best_band} Berry curvature",
            best["berry_curvature"],
        )
    )
    figures.extend(
        plot_heatmap(
            args.output_prefix,
            f"band{best_band}_metric_trace",
            f"Band {best_band} metric trace",
            best["metric_trace"],
        )
    )
    figures.extend(
        plot_heatmap(
            args.output_prefix,
            f"band{best_band}_ideal_violation",
            f"Band {best_band} Tr g - |Omega|",
            best["ideal_violation"],
        )
    )

    best_row = rows[best_band]
    print("Continuum BHZ placeholder topology/geometry diagnostics")
    print("These are placeholder parameters, not a material-paper reproduction or production FCI scan.")
    print(f"params={PLACEHOLDER_PARAMS}")
    print(f"LM_nm={args.LM:g} V0_meV={args.V0:g} Gcut={args.Gcut} Nk={args.Nk}")
    print(f"summary_csv={args.summary_csv}")
    for figure in figures:
        print(f"figure={figure}")
    print(
        "best_band="
        f"{best_band} chern={best_row['chern']:.12g} "
        f"bandwidth_meV={best_row['bandwidth_meV']:.6g} "
        f"indirect_gap_meV={best_row['indirect_gap_meV']:.6g} "
        f"flatness_ratio={best_row['flatness_ratio']:.6g} "
        f"berry_rel_fluctuation={best_row['berry_curvature_rel_fluctuation']:.6g}"
    )


if __name__ == "__main__":
    main()
