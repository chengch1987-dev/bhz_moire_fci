#!/usr/bin/env python3
"""Scan placeholder continuum BHZ single-particle miniband diagnostics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from bhzmoire.continuum_geometry import diagonalize_miniband_mesh, miniband_topology_geometry_diagnostics
from bhzmoire.continuum_params import get_continuum_bhz_preset, list_continuum_bhz_presets
from bhzmoire.continuum_scan_utils import resolve_band_index


def parse_float_list(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="placeholder_validation", choices=list_continuum_bhz_presets())
    parser.add_argument("--LM-values", default="20,25,30")
    parser.add_argument("--V0-values", default="0,1,2,4")
    parser.add_argument("--Gcut-values", default="1")
    parser.add_argument("--Nk-values", default="7")
    parser.add_argument("--max-bands", type=int, default=12)
    parser.add_argument(
        "--band-selector",
        choices=("all", "top_valence", "bottom_conduction", "index"),
        default="all",
        help="Band selection. top_valence=N_G-1 and bottom_conduction=N_G with zero-based indexing.",
    )
    parser.add_argument("--band-index", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/continuum_bhz_parameter_scan_placeholder.csv"),
    )
    parser.add_argument("--tiny", action="store_true", help="Run a minimal cheap grid for tests.")
    return parser.parse_args()


def row_from_diagnostics(
    preset_name: str,
    LM: float,
    V0: float,
    Gcut: int,
    Nk: int,
    band: int,
    diagnostics: dict[str, np.ndarray | float],
) -> dict[str, float | int | str]:
    bandwidth = float(diagnostics["bandwidth"])
    direct_gap = float(diagnostics["direct_gap"])
    flatness_direct = direct_gap / bandwidth if bandwidth > 0.0 else float("inf")
    berry_mean = float(diagnostics["berry_curvature_mean"])
    metric_ratio = (
        float(diagnostics["metric_trace_mean"]) / abs(berry_mean) if abs(berry_mean) > 1e-14 else float("inf")
    )
    return {
        "preset": preset_name,
        "LM_nm": LM,
        "V0_meV": V0,
        "Gcut": Gcut,
        "Nk": Nk,
        "band": band,
        "chern": float(diagnostics["chern"]),
        "bandwidth_W_meV": bandwidth,
        "direct_gap_meV": direct_gap,
        "indirect_gap_meV": float(diagnostics["indirect_gap"]),
        "flatness_direct_gap_over_W": float(flatness_direct),
        "berry_curvature_rel_fluctuation": float(diagnostics["berry_curvature_rel_fluctuation"]),
        "mean_metric_trace_over_abs_mean_berry_curvature": float(metric_ratio),
        "max_ideal_violation": float(diagnostics["ideal_violation_max"]),
    }


def write_rows(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "preset",
        "LM_nm",
        "V0_meV",
        "Gcut",
        "Nk",
        "band",
        "chern",
        "bandwidth_W_meV",
        "direct_gap_meV",
        "indirect_gap_meV",
        "flatness_direct_gap_over_W",
        "berry_curvature_rel_fluctuation",
        "mean_metric_trace_over_abs_mean_berry_curvature",
        "max_ideal_violation",
    ]
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    preset = get_continuum_bhz_preset(args.preset)
    if args.tiny:
        LM_values = [25.0]
        V0_values = [0.0, 2.0]
        Gcut_values = [0]
        Nk_values = [3]
        max_bands = 2
    else:
        LM_values = parse_float_list(args.LM_values)
        V0_values = parse_float_list(args.V0_values)
        Gcut_values = parse_int_list(args.Gcut_values)
        Nk_values = parse_int_list(args.Nk_values)
        max_bands = args.max_bands

    rows: list[dict[str, float | int | str]] = []
    for LM in LM_values:
        for V0 in V0_values:
            for Gcut in Gcut_values:
                for Nk in Nk_values:
                    mesh = diagonalize_miniband_mesh(Nk, preset.params, LM, Gcut, V0)
                    if args.band_selector == "all":
                        bands = range(min(max_bands, mesh.eigenvalues.shape[-1]))
                    else:
                        bands = [resolve_band_index(Gcut, args.band_selector, args.band_index)]
                    for band in bands:
                        diagnostics = miniband_topology_geometry_diagnostics(mesh, band, LM)
                        rows.append(row_from_diagnostics(preset.name, LM, V0, Gcut, Nk, band, diagnostics))

    write_rows(args.output, rows)
    print("Continuum BHZ single-particle parameter grid")
    print(f"preset={preset.name} placeholder={preset.is_placeholder}")
    print(f"output={args.output}")
    print(f"rows={len(rows)}")
    if preset.is_placeholder:
        print("This scan uses placeholder parameters only; it is not a material claim.")


if __name__ == "__main__":
    main()
