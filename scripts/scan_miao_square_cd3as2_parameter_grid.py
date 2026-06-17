#!/usr/bin/env python3
"""Coarse Cd3As2 square artificial moire BHZ parameter scan."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from bhzmoire.continuum_geometry import diagonalize_miniband_mesh, miniband_topology_geometry_diagnostics
from bhzmoire.continuum_params import get_continuum_bhz_preset
from bhzmoire.continuum_scan_utils import params_with_delta, resolve_band_index


FIELDNAMES = [
    "preset",
    "LM_nm",
    "delta_meV",
    "M_meV",
    "V0_meV",
    "Gcut",
    "Nk",
    "band_selector",
    "band",
    "chern",
    "chern_integer",
    "isolated_direct_gap_positive",
    "target_abs_chern_one",
    "bandwidth_W_meV",
    "direct_gap_meV",
    "indirect_gap_meV",
    "flatness_direct_gap_over_W",
    "berry_curvature_rel_fluctuation",
    "mean_metric_trace_over_abs_mean_berry_curvature",
    "max_ideal_violation",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="cd3as2_miao_square_delta_scan")
    parser.add_argument("--LM-values", nargs="+", type=float, default=[50.0])
    parser.add_argument("--delta-values", nargs="+", type=float, default=[-8.0, -6.0, -5.0, -4.0, -2.0, 0.0, 2.0])
    parser.add_argument("--V0-values", nargs="+", type=float, default=[0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0])
    parser.add_argument("--Gcut", type=int, default=3)
    parser.add_argument("--Nk", type=int, default=15)
    parser.add_argument(
        "--band-selector",
        choices=("top_valence", "bottom_conduction", "index"),
        default="top_valence",
        help="top_valence=N_G-1 and bottom_conduction=N_G with zero-based indexing.",
    )
    parser.add_argument("--band-index", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Write minimal outputs without diagonalization.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/miao_square_cd3as2_scan_top_valence_Gcut3_Nk15.csv"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/miao_square_cd3as2_scan_report.md"),
    )
    return parser.parse_args()


def diagnostics_row(
    preset_name: str,
    LM: float,
    delta: float,
    V0: float,
    Gcut: int,
    Nk: int,
    selector: str,
    band: int,
    diagnostics: dict[str, np.ndarray | float],
) -> dict[str, float | int | str | bool]:
    bandwidth = float(diagnostics["bandwidth"])
    direct_gap = float(diagnostics["direct_gap"])
    chern = float(diagnostics["chern"])
    chern_integer = int(np.rint(chern))
    berry_mean = float(diagnostics["berry_curvature_mean"])
    metric_ratio = (
        float(diagnostics["metric_trace_mean"]) / abs(berry_mean) if abs(berry_mean) > 1e-14 else float("inf")
    )
    return {
        "preset": preset_name,
        "LM_nm": LM,
        "delta_meV": delta,
        "M_meV": 0.5 * delta,
        "V0_meV": V0,
        "Gcut": Gcut,
        "Nk": Nk,
        "band_selector": selector,
        "band": band,
        "chern": chern,
        "chern_integer": chern_integer,
        "isolated_direct_gap_positive": direct_gap > 0.0,
        "target_abs_chern_one": abs(chern_integer) == 1 and abs(chern - chern_integer) < 1e-6,
        "bandwidth_W_meV": bandwidth,
        "direct_gap_meV": direct_gap,
        "indirect_gap_meV": float(diagnostics["indirect_gap"]),
        "flatness_direct_gap_over_W": direct_gap / bandwidth if bandwidth > 0.0 else float("inf"),
        "berry_curvature_rel_fluctuation": float(diagnostics["berry_curvature_rel_fluctuation"]),
        "mean_metric_trace_over_abs_mean_berry_curvature": float(metric_ratio),
        "max_ideal_violation": float(diagnostics["ideal_violation_max"]),
    }


def write_rows(path: Path, rows: list[dict[str, float | int | str | bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sort_candidates(rows: list[dict[str, float | int | str | bool]]) -> list[dict[str, float | int | str | bool]]:
    return sorted(
        rows,
        key=lambda row: (
            not bool(row["isolated_direct_gap_positive"]),
            not bool(row["target_abs_chern_one"]),
            -float(row["flatness_direct_gap_over_W"]),
            float(row["berry_curvature_rel_fluctuation"]),
            float(row["max_ideal_violation"]),
        ),
    )


def write_report(path: Path, rows: list[dict[str, float | int | str | bool]], dry_run: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ranked = sort_candidates(rows)
    isolated_chern = [
        row for row in rows if bool(row["isolated_direct_gap_positive"]) and bool(row["target_abs_chern_one"])
    ]
    lines = [
        "# Miao Square Cd3As2 Coarse Scan",
        "",
        "This is a one-spin-block continuum single-particle scan. It is not projected ED, "
        "not an interaction calculation, and not a many-body Chern calculation.",
        "",
        f"- dry_run: {dry_run}",
        f"- rows: {len(rows)}",
        f"- isolated_abs_chern_one_rows: {len(isolated_chern)}",
        "",
        "## Best Ranked Rows",
        "",
        "| rank | delta_meV | V0_meV | Chern | W_meV | direct_gap_meV | direct_gap/W | BC rel fluct. | max ideal violation |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(ranked[:10], start=1):
        lines.append(
            f"| {rank} | {row['delta_meV']} | {row['V0_meV']} | {row['chern']:.12g} | "
            f"{row['bandwidth_W_meV']:.6g} | {row['direct_gap_meV']:.6g} | "
            f"{row['flatness_direct_gap_over_W']:.6g} | {row['berry_curvature_rel_fluctuation']:.6g} | "
            f"{row['max_ideal_violation']:.6g} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def main() -> None:
    args = parse_args()
    preset = get_continuum_bhz_preset(args.preset)
    band = resolve_band_index(args.Gcut, args.band_selector, args.band_index)
    if args.dry_run:
        row = {
            "preset": preset.name,
            "LM_nm": args.LM_values[0],
            "delta_meV": args.delta_values[0],
            "M_meV": 0.5 * args.delta_values[0],
            "V0_meV": args.V0_values[0],
            "Gcut": args.Gcut,
            "Nk": args.Nk,
            "band_selector": args.band_selector,
            "band": band,
            "chern": float("nan"),
            "chern_integer": 0,
            "isolated_direct_gap_positive": False,
            "target_abs_chern_one": False,
            "bandwidth_W_meV": float("nan"),
            "direct_gap_meV": float("nan"),
            "indirect_gap_meV": float("nan"),
            "flatness_direct_gap_over_W": float("nan"),
            "berry_curvature_rel_fluctuation": float("nan"),
            "mean_metric_trace_over_abs_mean_berry_curvature": float("nan"),
            "max_ideal_violation": float("nan"),
        }
        write_rows(args.output, [row])
        write_report(args.report, [row], dry_run=True)
        print(f"dry_run_csv={args.output}")
        print(f"dry_run_report={args.report}")
        return

    rows: list[dict[str, float | int | str | bool]] = []
    for LM in args.LM_values:
        for delta in args.delta_values:
            params = params_with_delta(preset.params, delta)
            for V0 in args.V0_values:
                mesh = diagonalize_miniband_mesh(args.Nk, params, LM, args.Gcut, V0)
                diagnostics = miniband_topology_geometry_diagnostics(mesh, band, LM)
                rows.append(diagnostics_row(preset.name, LM, delta, V0, args.Gcut, args.Nk, args.band_selector, band, diagnostics))

    write_rows(args.output, rows)
    write_report(args.report, rows)
    ranked = sort_candidates(rows)
    print(f"csv={args.output}")
    print(f"report={args.report}")
    print(f"rows={len(rows)}")
    for rank, row in enumerate(ranked[:5], start=1):
        print(
            f"rank={rank} delta={row['delta_meV']} V0={row['V0_meV']} chern={row['chern']:.12g} "
            f"W={row['bandwidth_W_meV']:.6g} direct_gap={row['direct_gap_meV']:.6g} "
            f"flatness={row['flatness_direct_gap_over_W']:.6g}"
        )


if __name__ == "__main__":
    main()
