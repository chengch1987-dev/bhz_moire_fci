#!/usr/bin/env python3
"""Run standard-QWZ projected ED spectrum scans using the C++ sparse runner."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


DEFAULT_SYSTEMS = "3x6:6"
DEFAULT_ALPHAS = "1,10,50"
DEFAULT_STRENGTHS = "1.0"
DEFAULT_INTERACTIONS = "constant,gaussian"
DEFAULT_Q_LENGTH_SCALES = "1,8"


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
    q_length_scale: float
    strength: float
    band_mode: str

    @property
    def tag(self) -> str:
        alpha_tag = "alphaNA" if self.alpha is None else f"alpha{format_number(self.alpha)}"
        q_tag = f"qscale{format_number(self.q_length_scale)}"
        return f"{self.system.tag}_{self.band_mode}_{self.interaction}_{alpha_tag}_{q_tag}_g{format_number(self.strength)}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", default=DEFAULT_SYSTEMS)
    parser.add_argument("--m", type=float, default=-1.0)
    parser.add_argument("--band", choices=["lower", "upper"], default="lower")
    parser.add_argument("--alphas", default=DEFAULT_ALPHAS)
    parser.add_argument("--q-length-scales", default=DEFAULT_Q_LENGTH_SCALES)
    parser.add_argument("--strengths", default=DEFAULT_STRENGTHS)
    parser.add_argument("--band-mode", choices=["dispersive", "flat", "both"], default="both")
    parser.add_argument("--interactions", default=DEFAULT_INTERACTIONS)
    parser.add_argument("--num-eigs-per-sector", type=int, default=10)
    parser.add_argument("--ncv", type=int, default=40)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--output-dir", type=Path, default=Path("figures/ed/control_standard_qwz"))
    parser.add_argument("--runner", type=Path, default=Path("ed_cpp/build/run_spectrum"))
    parser.add_argument("--exporter", type=Path, default=Path("scripts/export_standard_qwz_projected_interaction_for_ed.py"))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def split_csv_arg(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_systems(text: str) -> list[SystemSpec]:
    systems = []
    for item in split_csv_arg(text):
        size, ne = item.split(":")
        n1, n2 = size.lower().split("x")
        systems.append(SystemSpec(int(n1), int(n2), int(ne)))
    return systems


def parse_float_list(text: str) -> list[float]:
    return [float(item) for item in split_csv_arg(text)]


def band_modes(mode: str) -> list[str]:
    return ["dispersive", "flat"] if mode == "both" else [mode]


def format_number(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def build_run_specs(args: argparse.Namespace) -> list[RunSpec]:
    specs = []
    for system in parse_systems(args.systems):
        for interaction in split_csv_arg(args.interactions):
            alpha_values: list[float | None] = [None] if interaction == "constant" else parse_float_list(args.alphas)
            for alpha in alpha_values:
                for q_length_scale in parse_float_list(args.q_length_scales):
                    for strength in parse_float_list(args.strengths):
                        for mode in band_modes(args.band_mode):
                            specs.append(RunSpec(system, interaction, alpha, q_length_scale, strength, mode))
    return specs


def export_prefix(output_dir: Path, spec: RunSpec) -> Path:
    return output_dir / "inputs" / f"standard_qwz_{spec.tag}"


def spectrum_csv_path(output_dir: Path, spec: RunSpec) -> Path:
    return output_dir / "spectra" / f"{spec.tag}_spectrum.csv"


def spectrum_summary_path(csv_path: Path) -> Path:
    return csv_path.with_name(csv_path.stem + "_summary.txt")


def export_summary_path(output_dir: Path, spec: RunSpec) -> Path:
    prefix = export_prefix(output_dir, spec)
    return prefix.with_name(prefix.name + "_summary.txt")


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
        "--m",
        f"{args.m:.17g}",
        "--band",
        args.band,
        "--interaction",
        spec.interaction,
        "--strength",
        f"{spec.strength:.17g}",
        "--q-length-scale",
        f"{spec.q_length_scale:.17g}",
        "--output-prefix",
        str(export_prefix(args.output_dir, spec)),
    ]
    if spec.alpha is not None:
        cmd.extend(["--alpha", f"{spec.alpha:.17g}"])
    cmd.append("--flatten-band" if spec.band_mode == "flat" else "--include-dispersion")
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


def lowest10_sector_string(path: Path) -> str:
    levels = parse_lowest_levels(path, 10)
    return ";".join(f"({row['K1']},{row['K2']})" for row in levels)


def row_from_summary(args: argparse.Namespace, spec: RunSpec, summary_path: Path) -> dict[str, object]:
    summary = parse_summary(summary_path)
    export_summary = parse_summary(export_summary_path(args.output_dir, spec))
    levels = parse_lowest_levels(summary_path, 4)
    row: dict[str, object] = {
        "N1": spec.system.N1,
        "N2": spec.system.N2,
        "Ne": spec.system.Ne,
        "Norb": spec.system.norb,
        "m": f"{args.m:g}",
        "band": args.band,
        "band_chern_fhs_nk31": export_summary.get("band_chern_fhs_nk31", ""),
        "interaction": spec.interaction,
        "alpha": "NA" if spec.alpha is None else f"{spec.alpha:g}",
        "q_length_scale": f"{spec.q_length_scale:g}",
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


CSV_COLUMNS = [
    "N1",
    "N2",
    "Ne",
    "Norb",
    "m",
    "band",
    "band_chern_fhs_nk31",
    "interaction",
    "alpha",
    "q_length_scale",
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
        return float(row["gap_ratio"])
    except (TypeError, ValueError):
        return float("-inf")


def write_report(path: Path, rows: list[dict[str, object]]) -> None:
    ranked = sorted(rows, key=finite_gap_ratio, reverse=True)
    lines = [
        "# Standard QWZ Projected Spectrum Scan\n\n",
        "This is an ordinary two-band QWZ control calculation, not an FCI claim.\n\n",
        "Superlattice best reference: 3x6 Ne=6 flat gaussian alpha=10 q-scale aM=8 gap_ratio about 40.7; theta1 and theta2 flux manifolds isolated.\n\n",
        "## Top Runs by Gap Ratio\n\n",
    ]
    for row in ranked[:12]:
        lines.append(
            f"- {row['N1']}x{row['N2']} Ne={row['Ne']} {row['band_mode']} {row['interaction']} alpha={row['alpha']} "
            f"q_length_scale={row['q_length_scale']} gap_ratio={row['gap_ratio']} width={row['ground_manifold_width']} gap={row['gap_after_three']}\n"
        )
    if ranked:
        best = ranked[0]
        lines.append(
            f"\nBest standard-QWZ gap_ratio={best['gap_ratio']} for {best['band_mode']} {best['interaction']} "
            f"alpha={best['alpha']} q_length_scale={best['q_length_scale']}.\n"
        )
    lines.append("\nNo flux insertion, many-body Chern number, structure factor, or entanglement spectrum is inferred from this scan alone.\n")
    path.write_text("".join(lines), encoding="ascii")


def resolve_runner(args: argparse.Namespace) -> None:
    if args.runner.exists():
        return
    fallback = Path("ed_cpp/build/run_dense_spectrum")
    if fallback.exists():
        args.runner = fallback
        return
    resolved = shutil.which(str(args.runner))
    if resolved is not None:
        args.runner = Path(resolved)


def main() -> None:
    args = parse_args()
    specs = build_run_specs(args)
    if args.dry_run:
        for spec in specs:
            print(" ".join(export_command(args, spec)))
            print(" ".join(spectrum_command(args, spec)))
        return
    resolve_runner(args)
    rows = []
    for spec in specs:
        run_checked(export_command(args, spec))
        run_checked(spectrum_command(args, spec))
        rows.append(row_from_summary(args, spec, spectrum_summary_path(spectrum_csv_path(args.output_dir, spec))))
    write_scan_summary(args.output_dir / "scan_summary.csv", rows)
    write_report(args.output_dir / "scan_report.md", rows)


if __name__ == "__main__":
    main()
