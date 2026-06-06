#!/usr/bin/env python3
"""Check continuum BHZ single-particle cutoff and mesh convergence."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from bhzmoire.continuum_geometry import diagonalize_miniband_mesh, miniband_topology_geometry_diagnostics
from bhzmoire.continuum_params import get_continuum_bhz_preset, list_continuum_bhz_presets


def parse_int_list(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="placeholder_validation", choices=list_continuum_bhz_presets())
    parser.add_argument("--LM", type=float, default=25.0)
    parser.add_argument("--V0", type=float, default=2.0)
    parser.add_argument("--band", type=int, default=0)
    parser.add_argument("--Gcut-values", default="0,1,2")
    parser.add_argument("--Nk-values", default="5,7,9")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/continuum_bhz_convergence_placeholder.csv"),
    )
    parser.add_argument("--tiny", action="store_true", help="Run a minimal cheap convergence grid for tests.")
    return parser.parse_args()


def write_rows(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "preset",
        "LM_nm",
        "V0_meV",
        "band",
        "Gcut",
        "Nk",
        "chern",
        "bandwidth_W_meV",
        "direct_gap_meV",
        "berry_curvature_rel_fluctuation",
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
        gcut_values = [0, 1]
        nk_values = [3]
        band = min(args.band, 1)
    else:
        gcut_values = parse_int_list(args.Gcut_values)
        nk_values = parse_int_list(args.Nk_values)
        band = args.band

    rows: list[dict[str, float | int | str]] = []
    for Gcut in gcut_values:
        for Nk in nk_values:
            mesh = diagonalize_miniband_mesh(Nk, preset.params, args.LM, Gcut, args.V0)
            if band >= mesh.eigenvalues.shape[-1]:
                raise ValueError(f"Band {band} is outside dimension {mesh.eigenvalues.shape[-1]} for Gcut={Gcut}.")
            diagnostics = miniband_topology_geometry_diagnostics(mesh, band, args.LM)
            rows.append(
                {
                    "preset": preset.name,
                    "LM_nm": args.LM,
                    "V0_meV": args.V0,
                    "band": band,
                    "Gcut": Gcut,
                    "Nk": Nk,
                    "chern": float(diagnostics["chern"]),
                    "bandwidth_W_meV": float(diagnostics["bandwidth"]),
                    "direct_gap_meV": float(diagnostics["direct_gap"]),
                    "berry_curvature_rel_fluctuation": float(diagnostics["berry_curvature_rel_fluctuation"]),
                }
            )

    write_rows(args.output, rows)
    print("Continuum BHZ single-particle convergence check")
    print(f"preset={preset.name} placeholder={preset.is_placeholder}")
    print(f"output={args.output}")
    print(f"rows={len(rows)}")
    if preset.is_placeholder:
        print("This convergence check uses placeholder parameters only; it is not a material claim.")


if __name__ == "__main__":
    main()
