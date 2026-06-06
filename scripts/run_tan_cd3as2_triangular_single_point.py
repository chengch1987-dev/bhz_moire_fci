#!/usr/bin/env python3
"""Run the Tan/Reddy/Fu/Devakul Cd3As2 triangular single-point diagnostic."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from bhzmoire.continuum_geometry import diagonalize_miniband_mesh, miniband_topology_geometry_diagnostics
from bhzmoire.continuum_params import get_continuum_bhz_preset
from bhzmoire.continuum_plane_wave import diagonalize_path, triangular_mbz_path
from bhzmoire.continuum_scan_utils import resolve_band_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="cd3as2_tan_valence_8nm_triangular")
    parser.add_argument("--aM", type=float, default=20.0)
    parser.add_argument("--V0", type=float, default=10.0)
    parser.add_argument("--phi", type=float, default=0.0)
    parser.add_argument("--Gcut", type=int, default=4)
    parser.add_argument("--Nk", type=int, default=21)
    parser.add_argument(
        "--band-selector",
        choices=("top_valence", "bottom_conduction", "index"),
        default="top_valence",
        help="top_valence=N_G-1 and bottom_conduction=N_G with zero-based indexing.",
    )
    parser.add_argument("--band-index", type=int, default=None)
    parser.add_argument("--path-points", type=int, default=40)
    parser.add_argument("--dry-run", action="store_true", help="Write minimal outputs without diagonalization.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/processed/tan_cd3as2_triangular_single_point.csv"),
    )
    parser.add_argument(
        "--figure-prefix",
        type=Path,
        default=Path("figures/single_particle/tan_cd3as2_triangular_single_point"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/tan_cd3as2_triangular_single_point_report.md"),
    )
    return parser.parse_args()


def scalar_row(
    preset_name: str,
    aM: float,
    V0: float,
    phi: float,
    Gcut: int,
    Nk: int,
    selector: str,
    band: int,
    diagnostics: dict[str, np.ndarray | float | bool],
) -> dict[str, float | int | str | bool]:
    bandwidth = float(diagnostics["bandwidth"])
    direct_gap = float(diagnostics["direct_gap"])
    berry_mean = float(diagnostics["berry_curvature_mean"])
    metric_ratio = (
        float(diagnostics["metric_trace_mean"]) / abs(berry_mean) if abs(berry_mean) > 1e-14 else float("inf")
    )
    return {
        "preset": preset_name,
        "aM_nm": aM,
        "V0_meV": V0,
        "phi": phi,
        "Gcut": Gcut,
        "Nk": Nk,
        "band_selector": selector,
        "band": band,
        "chern": float(diagnostics["chern"]),
        "bandwidth_W_meV": bandwidth,
        "direct_gap_meV": direct_gap,
        "indirect_gap_meV": float(diagnostics["indirect_gap"]),
        "flatness_direct_gap_over_W": direct_gap / bandwidth if bandwidth > 0.0 else float("inf"),
        "berry_curvature_rel_fluctuation": float(diagnostics["berry_curvature_rel_fluctuation"]),
        "mean_metric_trace_over_abs_mean_berry_curvature": metric_ratio,
        "metric_trace_mean": float(diagnostics["metric_trace_mean"]),
        "ideal_violation_mean": float(diagnostics["ideal_violation_mean"]),
        "max_ideal_violation": float(diagnostics["max_ideal_violation"]),
        "max_metric_trace": float(diagnostics["max_metric_trace"]),
        "max_metric_trace_on_boundary": bool(diagnostics["max_metric_trace_on_boundary"]),
        "max_ideal_violation_on_boundary": bool(diagnostics["max_ideal_violation_on_boundary"]),
    }


def write_single_row_csv(path: Path, row: dict[str, float | int | str | bool]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row), lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)


def plot_path_bands(
    path_prefix: Path,
    distances: np.ndarray,
    ticks: list[int],
    tick_labels: list[str],
    energies: np.ndarray,
    band: int,
) -> list[Path]:
    path_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for idx in range(energies.shape[1]):
        color = "tab:red" if idx == band else "0.35"
        lw = 1.4 if idx == band else 0.6
        ax.plot(distances, energies[:, idx], color=color, lw=lw)
    ax.set_xlabel("triangular mBZ path distance (1/nm)")
    ax.set_ylabel("energy (meV)")
    ax.set_title("Tan Cd3As2 triangular BHZ minibands")
    ax.set_xticks([distances[idx] for idx in ticks])
    ax.set_xticklabels(tick_labels)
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


def write_report(path: Path, row: dict[str, float | int | str | bool], figures: list[Path], dry_run: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = [
        "# Tan Cd3As2 Triangular Single-Point Diagnostic",
        "",
        "This is a one-spin-block continuum single-particle diagnostic. It is not projected ED, "
        "not an interaction calculation, and not a many-body Chern calculation.",
        "",
        f"- dry_run: {dry_run}",
        f"- preset: {row['preset']}",
        f"- aM_nm: {row['aM_nm']}",
        f"- V0_meV: {row['V0_meV']}",
        f"- phi: {row['phi']}",
        f"- Gcut: {row['Gcut']}",
        f"- Nk: {row['Nk']}",
        f"- band_selector: {row['band_selector']}",
        f"- selected_band_index_zero_based: {row['band']}",
        "",
        "## Diagnostics",
        "",
        f"- Chern number: {row['chern']}",
        f"- bandwidth_W_meV: {row['bandwidth_W_meV']}",
        f"- direct_gap_meV: {row['direct_gap_meV']}",
        f"- indirect_gap_meV: {row['indirect_gap_meV']}",
        f"- flatness_direct_gap_over_W: {row['flatness_direct_gap_over_W']}",
        f"- berry_curvature_rel_fluctuation: {row['berry_curvature_rel_fluctuation']}",
        f"- mean_metric_trace_over_abs_mean_berry_curvature: {row['mean_metric_trace_over_abs_mean_berry_curvature']}",
        f"- metric_trace_mean: {row['metric_trace_mean']}",
        f"- ideal_violation_mean: {row['ideal_violation_mean']}",
        f"- max_ideal_violation: {row['max_ideal_violation']}",
        f"- max_metric_trace: {row['max_metric_trace']}",
        f"- max_metric_trace_on_boundary: {row['max_metric_trace_on_boundary']}",
        f"- max_ideal_violation_on_boundary: {row['max_ideal_violation_on_boundary']}",
        "",
        "## Figures",
        "",
        *[f"- {figure}" for figure in figures],
        "",
    ]
    path.write_text("\n".join(text), encoding="ascii")


def main() -> None:
    args = parse_args()
    preset = get_continuum_bhz_preset(args.preset)
    band = resolve_band_index(args.Gcut, args.band_selector, args.band_index)
    if args.dry_run:
        row = {
            "preset": preset.name,
            "aM_nm": args.aM,
            "V0_meV": args.V0,
            "phi": args.phi,
            "Gcut": args.Gcut,
            "Nk": args.Nk,
            "band_selector": args.band_selector,
            "band": band,
            "chern": float("nan"),
            "bandwidth_W_meV": float("nan"),
            "direct_gap_meV": float("nan"),
            "indirect_gap_meV": float("nan"),
            "flatness_direct_gap_over_W": float("nan"),
            "berry_curvature_rel_fluctuation": float("nan"),
            "mean_metric_trace_over_abs_mean_berry_curvature": float("nan"),
            "metric_trace_mean": float("nan"),
            "ideal_violation_mean": float("nan"),
            "max_ideal_violation": float("nan"),
            "max_metric_trace": float("nan"),
            "max_metric_trace_on_boundary": False,
            "max_ideal_violation_on_boundary": False,
        }
        write_single_row_csv(args.csv, row)
        write_report(args.report, row, [], dry_run=True)
        print(f"dry_run_csv={args.csv}")
        print(f"dry_run_report={args.report}")
        return

    mesh = diagonalize_miniband_mesh(
        args.Nk,
        preset.params,
        args.aM,
        args.Gcut,
        args.V0,
        lattice_type="triangular",
        potential_type="triangular_one_shell",
        phi=args.phi,
    )
    diagnostics = miniband_topology_geometry_diagnostics(mesh, band, args.aM)
    row = scalar_row(preset.name, args.aM, args.V0, args.phi, args.Gcut, args.Nk, args.band_selector, band, diagnostics)
    write_single_row_csv(args.csv, row)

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
    figures = plot_path_bands(args.figure_prefix, distances, ticks, tick_labels, path_energies, band)
    selector_label = args.band_selector
    figures.extend(
        plot_heatmap(
            args.figure_prefix,
            f"{selector_label}_berry_curvature",
            f"{selector_label} Berry curvature",
            diagnostics["berry_curvature"],
        )
    )
    figures.extend(
        plot_heatmap(
            args.figure_prefix,
            f"{selector_label}_metric_trace",
            f"{selector_label} metric trace",
            diagnostics["metric_trace"],
        )
    )
    figures.extend(
        plot_heatmap(
            args.figure_prefix,
            f"{selector_label}_ideal_violation",
            f"{selector_label} Tr g - |Omega|",
            diagnostics["ideal_violation"],
        )
    )
    write_report(args.report, row, figures)
    print(f"csv={args.csv}")
    print(f"report={args.report}")
    for figure in figures:
        print(f"figure={figure}")
    print(
        f"band={band} chern={row['chern']:.12g} W={row['bandwidth_W_meV']:.6g} "
        f"direct_gap={row['direct_gap_meV']:.6g} flatness={row['flatness_direct_gap_over_W']:.6g}"
    )


if __name__ == "__main__":
    main()
