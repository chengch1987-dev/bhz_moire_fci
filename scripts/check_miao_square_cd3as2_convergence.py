#!/usr/bin/env python3
"""Cutoff and mesh convergence for a Miao square Cd3As2 candidate."""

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
    "bandwidth_W_meV",
    "direct_gap_meV",
    "indirect_gap_meV",
    "flatness_direct_gap_over_W",
    "berry_curvature_rel_fluctuation",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="cd3as2_miao_square_delta_scan")
    parser.add_argument("--LM", type=float, default=50.0)
    parser.add_argument("--delta", type=float, default=-5.0)
    parser.add_argument("--V0", type=float, default=4.0)
    parser.add_argument("--Gcut-values", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--Nk-values", nargs="+", type=int, default=[15, 21])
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
        default=Path("data/processed/miao_square_cd3as2_convergence_top_valence.csv"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/miao_square_cd3as2_convergence_report.md"),
    )
    return parser.parse_args()


def write_rows(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: list[dict[str, float | int | str]], dry_run: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Miao Square Cd3As2 Convergence Check",
        "",
        "This is a one-spin-block continuum single-particle convergence check. It is not ED, "
        "not projected interactions, and not a many-body Chern calculation.",
        "",
        f"- dry_run: {dry_run}",
        f"- rows: {len(rows)}",
        "",
        "| Gcut | Nk | band | Chern | W_meV | direct_gap_meV | direct_gap/W | BC rel fluct. |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['Gcut']} | {row['Nk']} | {row['band']} | {row['chern']:.12g} | "
            f"{row['bandwidth_W_meV']:.6g} | {row['direct_gap_meV']:.6g} | "
            f"{row['flatness_direct_gap_over_W']:.6g} | {row['berry_curvature_rel_fluctuation']:.6g} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def main() -> None:
    args = parse_args()
    preset = get_continuum_bhz_preset(args.preset)
    if args.dry_run:
        band = resolve_band_index(args.Gcut_values[0], args.band_selector, args.band_index)
        row = {
            "preset": preset.name,
            "LM_nm": args.LM,
            "delta_meV": args.delta,
            "M_meV": 0.5 * args.delta,
            "V0_meV": args.V0,
            "Gcut": args.Gcut_values[0],
            "Nk": args.Nk_values[0],
            "band_selector": args.band_selector,
            "band": band,
            "chern": float("nan"),
            "bandwidth_W_meV": float("nan"),
            "direct_gap_meV": float("nan"),
            "indirect_gap_meV": float("nan"),
            "flatness_direct_gap_over_W": float("nan"),
            "berry_curvature_rel_fluctuation": float("nan"),
        }
        write_rows(args.output, [row])
        write_report(args.report, [row], dry_run=True)
        print(f"dry_run_csv={args.output}")
        print(f"dry_run_report={args.report}")
        return

    params = params_with_delta(preset.params, args.delta)
    rows: list[dict[str, float | int | str]] = []
    for Gcut in args.Gcut_values:
        band = resolve_band_index(Gcut, args.band_selector, args.band_index)
        for Nk in args.Nk_values:
            mesh = diagonalize_miniband_mesh(Nk, params, args.LM, Gcut, args.V0)
            diagnostics = miniband_topology_geometry_diagnostics(mesh, band, args.LM)
            bandwidth = float(diagnostics["bandwidth"])
            direct_gap = float(diagnostics["direct_gap"])
            rows.append(
                {
                    "preset": preset.name,
                    "LM_nm": args.LM,
                    "delta_meV": args.delta,
                    "M_meV": 0.5 * args.delta,
                    "V0_meV": args.V0,
                    "Gcut": Gcut,
                    "Nk": Nk,
                    "band_selector": args.band_selector,
                    "band": band,
                    "chern": float(diagnostics["chern"]),
                    "bandwidth_W_meV": bandwidth,
                    "direct_gap_meV": direct_gap,
                    "indirect_gap_meV": float(diagnostics["indirect_gap"]),
                    "flatness_direct_gap_over_W": direct_gap / bandwidth if bandwidth > 0.0 else float("inf"),
                    "berry_curvature_rel_fluctuation": float(diagnostics["berry_curvature_rel_fluctuation"]),
                }
            )

    write_rows(args.output, rows)
    write_report(args.report, rows)
    print(f"csv={args.output}")
    print(f"report={args.report}")
    print(f"rows={len(rows)}")
    for row in rows:
        print(
            f"Gcut={row['Gcut']} Nk={row['Nk']} band={row['band']} chern={row['chern']:.12g} "
            f"W={row['bandwidth_W_meV']:.6g} direct_gap={row['direct_gap_meV']:.6g} "
            f"flatness={row['flatness_direct_gap_over_W']:.6g}"
        )


if __name__ == "__main__":
    main()
