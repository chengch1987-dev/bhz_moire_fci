#!/usr/bin/env python3
"""Refine top Miao square Cd3As2 near-gap candidates at larger cutoff/mesh."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from bhzmoire.continuum_geometry import diagonalize_miniband_mesh, miniband_topology_geometry_diagnostics
from bhzmoire.continuum_params import get_continuum_bhz_preset
from bhzmoire.continuum_scan_utils import near_gap_band_label, num_g_vectors, params_with_delta


FIELDNAMES = [
    "preset",
    "LM_nm",
    "delta_meV",
    "M_meV",
    "V0_meV",
    "Gcut",
    "Nk",
    "band",
    "band_offset_from_gap",
    "band_label",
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
    "max_metric_trace",
    "boundary_max_metric_trace",
    "interior_max_metric_trace",
    "max_metric_trace_on_boundary",
    "boundary_max_ideal_violation",
    "interior_max_ideal_violation",
    "max_ideal_violation_on_boundary",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/processed/miao_square_cd3as2_near_gap_scan_Gcut3_Nk15.csv"),
    )
    parser.add_argument("--preset", default="cd3as2_miao_square_delta_scan")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--Gcut", type=int, default=4)
    parser.add_argument("--Nk", type=int, default=21)
    parser.add_argument("--dry-run", action="store_true", help="Write minimal outputs without diagonalization.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/miao_square_cd3as2_refined_candidates_Gcut4_Nk21.csv"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/miao_square_cd3as2_refined_candidates_report.md"),
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, float | int | str | bool]]:
    with path.open(newline="", encoding="ascii") as handle:
        rows = []
        for row in csv.DictReader(handle):
            parsed: dict[str, float | int | str | bool] = dict(row)
            for key in (
                "LM_nm",
                "delta_meV",
                "M_meV",
                "V0_meV",
                "chern",
                "bandwidth_W_meV",
                "direct_gap_meV",
                "indirect_gap_meV",
                "flatness_direct_gap_over_W",
                "berry_curvature_rel_fluctuation",
                "mean_metric_trace_over_abs_mean_berry_curvature",
                "max_ideal_violation",
            ):
                parsed[key] = float(row[key])
            for key in ("Gcut", "Nk", "band", "band_offset_from_gap", "chern_integer"):
                parsed[key] = int(row[key])
            for key in (
                "isolated_direct_gap_positive",
                "target_abs_chern_one",
                "max_metric_trace_on_boundary",
                "max_ideal_violation_on_boundary",
            ):
                parsed[key] = row[key] == "True"
            rows.append(parsed)
    return rows


def row_from_diagnostics(
    preset_name: str,
    LM: float,
    delta: float,
    V0: float,
    Gcut: int,
    Nk: int,
    band: int,
    diagnostics: dict[str, np.ndarray | float | bool],
) -> dict[str, float | int | str | bool]:
    bandwidth = float(diagnostics["bandwidth"])
    direct_gap = float(diagnostics["direct_gap"])
    chern = float(diagnostics["chern"])
    chern_integer = int(np.rint(chern))
    berry_mean = float(diagnostics["berry_curvature_mean"])
    metric_ratio = (
        float(diagnostics["metric_trace_mean"]) / abs(berry_mean) if abs(berry_mean) > 1e-14 else float("inf")
    )
    n_g = num_g_vectors(Gcut)
    return {
        "preset": preset_name,
        "LM_nm": LM,
        "delta_meV": delta,
        "M_meV": 0.5 * delta,
        "V0_meV": V0,
        "Gcut": Gcut,
        "Nk": Nk,
        "band": band,
        "band_offset_from_gap": band - n_g,
        "band_label": near_gap_band_label(Gcut, band),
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
        "max_ideal_violation": float(diagnostics["max_ideal_violation"]),
        "max_metric_trace": float(diagnostics["max_metric_trace"]),
        "boundary_max_metric_trace": float(diagnostics["boundary_max_metric_trace"]),
        "interior_max_metric_trace": float(diagnostics["interior_max_metric_trace"]),
        "max_metric_trace_on_boundary": bool(diagnostics["max_metric_trace_on_boundary"]),
        "boundary_max_ideal_violation": float(diagnostics["boundary_max_ideal_violation"]),
        "interior_max_ideal_violation": float(diagnostics["interior_max_ideal_violation"]),
        "max_ideal_violation_on_boundary": bool(diagnostics["max_ideal_violation_on_boundary"]),
    }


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


def write_rows(path: Path, rows: list[dict[str, float | int | str | bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: list[dict[str, float | int | str | bool]], dry_run: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ranked = sort_candidates(rows)
    lines = [
        "# Miao Square Cd3As2 Refined Candidates",
        "",
        "This is a one-spin-block continuum single-particle refinement. It does not include interactions, "
        "projected ED, many-body Chern number, spinful FTI, or C3 potentials.",
        "",
        f"- dry_run: {dry_run}",
        f"- rows: {len(rows)}",
        "",
        "| rank | LM | delta | V0 | band | label | Chern | W | direct gap | direct_gap/W | BC fluct. | max ideal | metric boundary? | ideal boundary? |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | {row['LM_nm']} | {row['delta_meV']} | {row['V0_meV']} | {row['band']} | "
            f"{row['band_label']} | {row['chern']:.12g} | {row['bandwidth_W_meV']:.6g} | "
            f"{row['direct_gap_meV']:.6g} | {row['flatness_direct_gap_over_W']:.6g} | "
            f"{row['berry_curvature_rel_fluctuation']:.6g} | {row['max_ideal_violation']:.6g} | "
            f"{row['max_metric_trace_on_boundary']} | {row['max_ideal_violation_on_boundary']} |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="ascii")


def main() -> None:
    args = parse_args()
    preset = get_continuum_bhz_preset(args.preset)
    if args.dry_run:
        row = {
            "preset": preset.name,
            "LM_nm": 50.0,
            "delta_meV": -5.0,
            "M_meV": -2.5,
            "V0_meV": 4.0,
            "Gcut": args.Gcut,
            "Nk": args.Nk,
            "band": num_g_vectors(args.Gcut) - 1,
            "band_offset_from_gap": -1,
            "band_label": "valence-1",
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
            "max_metric_trace": float("nan"),
            "boundary_max_metric_trace": float("nan"),
            "interior_max_metric_trace": float("nan"),
            "max_metric_trace_on_boundary": False,
            "boundary_max_ideal_violation": float("nan"),
            "interior_max_ideal_violation": float("nan"),
            "max_ideal_violation_on_boundary": False,
        }
        write_rows(args.output, [row])
        write_report(args.report, [row], dry_run=True)
        print(f"dry_run_csv={args.output}")
        print(f"dry_run_report={args.report}")
        return

    coarse_rows = sort_candidates(read_rows(args.input))[: args.top_n]
    refined: list[dict[str, float | int | str | bool]] = []
    n_g = num_g_vectors(args.Gcut)
    for candidate in coarse_rows:
        offset = int(candidate["band_offset_from_gap"])
        band = n_g + offset
        params = params_with_delta(preset.params, float(candidate["delta_meV"]))
        mesh = diagonalize_miniband_mesh(args.Nk, params, float(candidate["LM_nm"]), args.Gcut, float(candidate["V0_meV"]))
        diagnostics = miniband_topology_geometry_diagnostics(mesh, band, float(candidate["LM_nm"]))
        refined.append(
            row_from_diagnostics(
                preset.name,
                float(candidate["LM_nm"]),
                float(candidate["delta_meV"]),
                float(candidate["V0_meV"]),
                args.Gcut,
                args.Nk,
                band,
                diagnostics,
            )
        )

    write_rows(args.output, refined)
    write_report(args.report, refined)
    ranked = sort_candidates(refined)
    print(f"csv={args.output}")
    print(f"report={args.report}")
    print(f"rows={len(refined)}")
    for rank, row in enumerate(ranked, start=1):
        print(
            f"rank={rank} LM={row['LM_nm']} delta={row['delta_meV']} V0={row['V0_meV']} "
            f"band={row['band']} label={row['band_label']} C={row['chern']:.12g} "
            f"W={row['bandwidth_W_meV']:.6g} direct_gap={row['direct_gap_meV']:.6g} "
            f"flatness={row['flatness_direct_gap_over_W']:.6g} bc_fluct={row['berry_curvature_rel_fluctuation']:.6g}"
        )


if __name__ == "__main__":
    main()
