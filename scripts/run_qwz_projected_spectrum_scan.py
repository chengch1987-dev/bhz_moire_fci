#!/usr/bin/env python3
"""Run small projected-QWZ ED spectrum scans using the C++ sparse runner."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


DEFAULT_SYSTEMS = "3x4:4,3x5:5,3x6:6"
DEFAULT_ALPHAS = "0,1,10,50"
DEFAULT_STRENGTHS = "1.0"
DEFAULT_INTERACTIONS = "constant,gaussian"


@dataclass(frozen=True)
class SystemSpec:
    N1: int
    N2: int
    Ne: int

    @property
    def tag(self) -> str:
        return f"{self.N1}x{self.N2}_Ne{self.Ne}"

    @property
    def norb(self) -> int:
        return self.N1 * self.N2


@dataclass(frozen=True)
class RunSpec:
    system: SystemSpec
    interaction: str
    alpha: float | None
    strength: float
    band_mode: str

    @property
    def tag(self) -> str:
        alpha_tag = "alphaNA" if self.alpha is None else f"alpha{format_number(self.alpha)}"
        return f"{self.system.tag}_{self.band_mode}_{self.interaction}_{alpha_tag}_g{format_number(self.strength)}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", default=DEFAULT_SYSTEMS)
    parser.add_argument("--alphas", default=DEFAULT_ALPHAS)
    parser.add_argument("--strengths", default=DEFAULT_STRENGTHS)
    parser.add_argument("--band-mode", choices=["dispersive", "flat", "both"], default="both")
    parser.add_argument("--interactions", default=DEFAULT_INTERACTIONS)
    parser.add_argument("--num-eigs-per-sector", type=int, default=10)
    parser.add_argument("--ncv", type=int, default=40)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--output-dir", type=Path, default=Path("figures/ed/scan_qwz_projected"))
    parser.add_argument("--runner", type=Path, default=Path("ed_cpp/build/run_spectrum"))
    parser.add_argument("--exporter", type=Path, default=Path("scripts/export_qwz_projected_interaction_for_ed.py"))
    parser.add_argument("--plotter", type=Path, default=Path("scripts/plot_ed_spectrum_summary.py"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def parse_systems(text: str) -> list[SystemSpec]:
    systems = []
    for item in split_csv_arg(text):
        size, ne = item.split(":")
        n1, n2 = size.lower().split("x")
        systems.append(SystemSpec(int(n1), int(n2), int(ne)))
    return systems


def split_csv_arg(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_float_list(text: str) -> list[float]:
    return [float(item) for item in split_csv_arg(text)]


def band_modes(mode: str) -> list[str]:
    return ["dispersive", "flat"] if mode == "both" else [mode]


def build_run_specs(args: argparse.Namespace) -> list[RunSpec]:
    specs = []
    systems = parse_systems(args.systems)
    interactions = split_csv_arg(args.interactions)
    alphas = parse_float_list(args.alphas)
    strengths = parse_float_list(args.strengths)
    for system in systems:
        for interaction in interactions:
            alpha_values: list[float | None] = [None] if interaction == "constant" else alphas
            for alpha in alpha_values:
                for strength in strengths:
                    for mode in band_modes(args.band_mode):
                        specs.append(RunSpec(system, interaction, alpha, strength, mode))
    return specs


def export_prefix(output_dir: Path, spec: RunSpec) -> Path:
    return output_dir / "inputs" / f"qwz_projected_{spec.tag}"


def spectrum_csv_path(output_dir: Path, spec: RunSpec) -> Path:
    return output_dir / "spectra" / f"{spec.tag}_spectrum.csv"


def spectrum_summary_path(csv_path: Path) -> Path:
    return csv_path.with_name(csv_path.stem + "_summary.txt")


def format_number(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def export_command(args: argparse.Namespace, spec: RunSpec) -> list[str]:
    cmd = [
        sys.executable,
        str(args.exporter),
        "--N1",
        str(spec.system.N1),
        "--N2",
        str(spec.system.N2),
        "--Ne",
        str(spec.system.Ne),
        "--interaction",
        spec.interaction,
        "--strength",
        f"{spec.strength:.17g}",
        "--output-prefix",
        str(export_prefix(args.output_dir, spec)),
    ]
    if spec.alpha is not None:
        cmd.extend(["--alpha", f"{spec.alpha:.17g}"])
    if spec.band_mode == "flat":
        cmd.append("--flatten-band")
    else:
        cmd.append("--include-dispersion")
    return cmd


def spectrum_command(args: argparse.Namespace, spec: RunSpec) -> list[str]:
    prefix = export_prefix(args.output_dir, spec)
    return [
        str(args.runner),
        "--solver",
        "sparse",
        "--N1",
        str(spec.system.N1),
        "--N2",
        str(spec.system.N2),
        "--Ne",
        str(spec.system.Ne),
        "--one-body",
        str(prefix.with_name(prefix.name + "_one_body.csv")),
        "--two-body",
        str(prefix.with_name(prefix.name + "_two_body.csv")),
        "--output",
        str(spectrum_csv_path(args.output_dir, spec)),
        "--num-eigs-per-sector",
        str(args.num_eigs_per_sector),
        "--ncv",
        str(args.ncv),
        "--max-iter",
        str(args.max_iter),
        "--tol",
        f"{args.tol:.17g}",
    ]


def run_checked(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def parse_summary(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="ascii").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def parse_lowest_levels(path: Path, count: int = 4) -> list[dict[str, str]]:
    rows = []
    marker = False
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("lowest_10="):
            marker = True
            continue
        if marker and line.strip():
            fields = line.split(",")
            rows.append({"level": fields[0], "energy": fields[1], "K1": fields[2], "K2": fields[3], "sector_dim": fields[4]})
            if len(rows) >= count:
                break
    return rows


def row_from_summary(spec: RunSpec, summary_path: Path) -> dict[str, object]:
    summary = parse_summary(summary_path)
    levels = parse_lowest_levels(summary_path, 4)
    row: dict[str, object] = {
        "N1": spec.system.N1,
        "N2": spec.system.N2,
        "Ne": spec.system.Ne,
        "Norb": spec.system.norb,
        "interaction": spec.interaction,
        "alpha": "NA" if spec.alpha is None else f"{spec.alpha:g}",
        "strength": f"{spec.strength:g}",
        "band_mode": spec.band_mode,
        "total_dim": summary.get("total_hilbert_dim", ""),
        "max_sector_dim": summary.get("max_sector_dim", ""),
        "max_hermiticity_error": summary.get("max_hermiticity_error", ""),
        "failed_sectors": summary.get("failed_sectors", ""),
        "ground_manifold_width": summary.get("ground_manifold_width", ""),
        "gap_after_three": summary.get("gap_after_three", ""),
        "gap_ratio": summary.get("gap_ratio", ""),
        "lowest10_sectors": lowest10_sector_string(summary_path),
    }
    for i in range(4):
        if i < len(levels):
            row[f"E{i}"] = levels[i]["energy"]
            row[f"K1_{i}"] = levels[i]["K1"]
            row[f"K2_{i}"] = levels[i]["K2"]
        else:
            row[f"E{i}"] = ""
            row[f"K1_{i}"] = ""
            row[f"K2_{i}"] = ""
    return row


def lowest10_sector_string(path: Path) -> str:
    levels = parse_lowest_levels(path, 10)
    return ";".join(f"({row['K1']},{row['K2']})" for row in levels)


CSV_COLUMNS = [
    "N1",
    "N2",
    "Ne",
    "Norb",
    "interaction",
    "alpha",
    "strength",
    "band_mode",
    "total_dim",
    "max_sector_dim",
    "max_hermiticity_error",
    "failed_sectors",
    "E0",
    "K1_0",
    "K2_0",
    "E1",
    "K1_1",
    "K2_1",
    "E2",
    "K1_2",
    "K2_2",
    "E3",
    "K1_3",
    "K2_3",
    "ground_manifold_width",
    "gap_after_three",
    "gap_ratio",
    "lowest10_sectors",
]


def write_scan_summary(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def finite_gap_ratio(row: dict[str, object]) -> float:
    try:
        value = float(row["gap_ratio"])
    except (TypeError, ValueError):
        return float("-inf")
    return value


def write_report(path: Path, rows: list[dict[str, object]]) -> None:
    ranked = sorted(rows, key=finite_gap_ratio, reverse=True)
    ranked_3x6 = [row for row in ranked if int(row["N1"]) == 3 and int(row["N2"]) == 6]
    lines = ["# QWZ Projected Spectrum Scan\n\n", "This is a sparse-ED toy scan, not an FCI claim.\n\n"]
    lines.append(f"Total runs: {len(rows)}\n\n")
    lines.append("## Top Runs by Gap Ratio\n\n")
    lines.extend(format_ranked_rows(ranked[:10]))
    lines.append("\n## Top 3x6 Runs by Gap Ratio\n\n")
    lines.extend(format_ranked_rows(ranked_3x6[:10]))
    lines.append("\n## Flat vs Dispersive 3x6\n\n")
    lines.extend(compare_category(ranked_3x6, "band_mode"))
    lines.append("\n## Constant vs Gaussian 3x6\n\n")
    lines.extend(compare_category(ranked_3x6, "interaction"))
    lines.append("\nNo flux insertion, many-body Chern number, structure factor, or entanglement spectrum was computed.\n")
    path.write_text("".join(lines), encoding="ascii")


def format_ranked_rows(rows: list[dict[str, object]]) -> list[str]:
    lines = []
    for row in rows:
        lines.append(
            f"- {row['N1']}x{row['N2']} Ne={row['Ne']} {row['band_mode']} {row['interaction']} "
            f"alpha={row['alpha']} gap_ratio={row['gap_ratio']} width={row['ground_manifold_width']} gap={row['gap_after_three']}\n"
        )
    return lines


def compare_category(rows: list[dict[str, object]], key: str) -> list[str]:
    best: dict[str, float] = {}
    for row in rows:
        label = str(row[key])
        best[label] = max(best.get(label, float("-inf")), finite_gap_ratio(row))
    return [f"- best {key}={label}: gap_ratio={value:g}\n" for label, value in sorted(best.items())]


def copy_selected_plots(args: argparse.Namespace, rows: list[dict[str, object]]) -> None:
    selected = []
    for N2 in (4, 5, 6):
        candidates = [row for row in rows if int(row["N1"]) == 3 and int(row["N2"]) == N2]
        if candidates:
            selected.append(max(candidates, key=finite_gap_ratio))
    for row in selected:
        tag = spec_tag_from_row(row)
        csv_path = args.output_dir / "spectra" / f"{tag}_spectrum.csv"
        if csv_path.exists():
            run_checked([sys.executable, str(args.plotter), "--csv", str(csv_path), "--output", str(args.output_dir / f"best_{row['N1']}x{row['N2']}_{tag}")])


def spec_tag_from_row(row: dict[str, object]) -> str:
    system = SystemSpec(int(row["N1"]), int(row["N2"]), int(row["Ne"]))
    alpha = None if row["alpha"] == "NA" else float(row["alpha"])
    spec = RunSpec(system, str(row["interaction"]), alpha, float(row["strength"]), str(row["band_mode"]))
    return spec.tag


def main() -> None:
    args = parse_args()
    specs = build_run_specs(args)
    rows = []
    if args.dry_run:
        for spec in specs:
            print(" ".join(export_command(args, spec)))
            print(" ".join(spectrum_command(args, spec)))
        return

    if not args.runner.exists():
        fallback = Path("ed_cpp/build/run_dense_spectrum")
        if fallback.exists():
            args.runner = fallback
    for spec in specs:
        run_checked(export_command(args, spec))
        run_checked(spectrum_command(args, spec))
        rows.append(row_from_summary(spec, spectrum_summary_path(spectrum_csv_path(args.output_dir, spec))))

    write_scan_summary(args.output_dir / "scan_summary.csv", rows)
    write_report(args.output_dir / "scan_report.md", rows)
    copy_selected_plots(args, rows)


if __name__ == "__main__":
    main()
