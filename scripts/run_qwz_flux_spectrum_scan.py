#!/usr/bin/env python3
"""Run a one-parameter flux-insertion spectrum scan for projected QWZ ED."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path("figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N1", type=int, default=3)
    parser.add_argument("--N2", type=int, default=6)
    parser.add_argument("--Ne", type=int, default=6)
    parser.add_argument("--m", type=float, default=-1.3)
    parser.add_argument("--aM", type=int, default=8)
    parser.add_argument("--V0", type=float, default=0.85)
    parser.add_argument("--band", type=int, default=83)
    parser.add_argument("--interaction", choices=["gaussian", "constant"], default="gaussian")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--band-mode", choices=["dispersive", "flat"], default="flat")
    parser.add_argument("--num-theta", type=int, default=13)
    parser.add_argument("--theta-direction", choices=["theta1", "theta2"], default="theta1")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--runner", type=Path, default=Path("ed_cpp/build/run_dense_spectrum"))
    parser.add_argument("--exporter", type=Path, default=Path("scripts/export_qwz_projected_interaction_for_ed.py"))
    parser.add_argument("--num-eigs-per-sector", type=int, default=10)
    parser.add_argument("--ncv", type=int, default=40)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--tol", type=float, default=1e-10)
    return parser.parse_args()


def format_number(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def theta_values(num_theta: int) -> list[float]:
    if num_theta < 2:
        raise ValueError("--num-theta must be at least 2")
    return [2.0 * math.pi * j / (num_theta - 1) for j in range(num_theta)]


def prefix_for_theta(output_dir: Path, theta_index: int) -> Path:
    return output_dir / "inputs" / f"theta_{theta_index:03d}" / "qwz_projected"


def spectrum_csv_for_theta(output_dir: Path, theta_index: int) -> Path:
    return output_dir / "spectra" / f"theta_{theta_index:03d}_spectrum.csv"


def summary_path_for_csv(csv_path: Path) -> Path:
    return csv_path.with_name(csv_path.stem + "_summary.txt")


def export_command(args: argparse.Namespace, theta1: float, theta2: float, theta_index: int) -> list[str]:
    cmd = [
        sys.executable,
        str(args.exporter),
        "--N1",
        str(args.N1),
        "--N2",
        str(args.N2),
        "--Ne",
        str(args.Ne),
        "--m",
        f"{args.m:.17g}",
        "--aM",
        str(args.aM),
        "--V0",
        f"{args.V0:.17g}",
        "--band",
        str(args.band),
        "--interaction",
        args.interaction,
        "--strength",
        f"{args.strength:.17g}",
        "--alpha",
        f"{args.alpha:.17g}",
        "--theta1",
        f"{theta1:.17g}",
        "--theta2",
        f"{theta2:.17g}",
        "--output-prefix",
        str(prefix_for_theta(args.output_dir, theta_index)),
    ]
    cmd.append("--flatten-band" if args.band_mode == "flat" else "--include-dispersion")
    return cmd


def spectrum_command(args: argparse.Namespace, theta_index: int) -> list[str]:
    prefix = prefix_for_theta(args.output_dir, theta_index)
    return [
        str(args.runner),
        "--solver",
        "sparse",
        "--N1",
        str(args.N1),
        "--N2",
        str(args.N2),
        "--Ne",
        str(args.Ne),
        "--one-body",
        str(prefix.with_name(prefix.name + "_one_body.csv")),
        "--two-body",
        str(prefix.with_name(prefix.name + "_two_body.csv")),
        "--output",
        str(spectrum_csv_for_theta(args.output_dir, theta_index)),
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


def read_spectrum_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return [row for row in csv.DictReader(handle) if int(row["skipped"]) == 0]


def sorted_global_levels(path: Path) -> list[dict[str, str]]:
    rows = read_spectrum_rows(path)
    return sorted(rows, key=lambda row: (float(row["energy"]), int(row["K2"]), int(row["K1"]), int(row["level_index"])))


def parse_summary(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="ascii").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


SPECTRUM_COLUMNS = ["theta_index", "theta1", "theta2", "global_level", "energy", "K1", "K2", "sector_dim"]
GAP_COLUMNS = [
    "theta_index",
    "theta1",
    "theta2",
    "E0",
    "E1",
    "E2",
    "E3",
    "ground_manifold_width",
    "gap_after_three",
    "gap_ratio",
    "lowest3_sectors",
]


def spectrum_summary_rows(theta_index: int, theta1: float, theta2: float, levels: list[dict[str, str]], count: int = 12) -> list[dict[str, object]]:
    rows = []
    for global_level, level in enumerate(levels[:count]):
        rows.append(
            {
                "theta_index": theta_index,
                "theta1": f"{theta1:.17g}",
                "theta2": f"{theta2:.17g}",
                "global_level": global_level,
                "energy": level["energy"],
                "K1": level["K1"],
                "K2": level["K2"],
                "sector_dim": level["sector_dim"],
            }
        )
    return rows


def gap_summary_row(theta_index: int, theta1: float, theta2: float, levels: list[dict[str, str]]) -> dict[str, object]:
    energies = [float(row["energy"]) for row in levels]
    if len(energies) < 4:
        raise ValueError("Need at least four global levels to compute three-state gap diagnostics")
    width = energies[2] - energies[0]
    gap = energies[3] - energies[2]
    gap_ratio = gap / max(width, 1e-14)
    lowest3 = ";".join(f"({levels[i]['K1']},{levels[i]['K2']})" for i in range(3))
    return {
        "theta_index": theta_index,
        "theta1": f"{theta1:.17g}",
        "theta2": f"{theta2:.17g}",
        "E0": f"{energies[0]:.17g}",
        "E1": f"{energies[1]:.17g}",
        "E2": f"{energies[2]:.17g}",
        "E3": f"{energies[3]:.17g}",
        "ground_manifold_width": f"{width:.17g}",
        "gap_after_three": f"{gap:.17g}",
        "gap_ratio": f"{gap_ratio:.17g}",
        "lowest3_sectors": lowest3,
    }


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reconnects(spectrum_rows: list[dict[str, object]], num_levels: int = 12, tol: float = 1e-7) -> bool:
    by_theta: dict[int, list[float]] = {}
    for row in spectrum_rows:
        by_theta.setdefault(int(row["theta_index"]), []).append(float(row["energy"]))
    first = sorted(by_theta[min(by_theta)])[:num_levels]
    last = sorted(by_theta[max(by_theta)])[:num_levels]
    if len(first) != len(last):
        return False
    return max(abs(a - b) for a, b in zip(first, last)) <= tol


def write_report(path: Path, args: argparse.Namespace, gap_rows: list[dict[str, object]], spectrum_rows: list[dict[str, object]]) -> None:
    min_gap = min(float(row["gap_after_three"]) for row in gap_rows)
    max_width = max(float(row["ground_manifold_width"]) for row in gap_rows)
    min_ratio = min(float(row["gap_ratio"]) for row in gap_rows)
    isolated = all(float(row["gap_after_three"]) > 0.0 for row in gap_rows)
    closed = reconnects(spectrum_rows)
    lines = [
        "# QWZ Flux Spectrum Scan\n\n",
        "This is a spectral-flow diagnostic only. No FCI claim is made.\n\n",
        "## Parameters\n\n",
        f"- N1={args.N1}, N2={args.N2}, Ne={args.Ne}\n",
        f"- m={args.m:g}, aM={args.aM}, V0={args.V0:g}, band={args.band}\n",
        f"- band_mode={args.band_mode}, interaction={args.interaction}, alpha={args.alpha:g}, strength={args.strength:g}\n",
        f"- theta_direction={args.theta_direction}, num_theta={args.num_theta}\n\n",
        "## Diagnostics\n\n",
        f"- minimum gap_after_three: {min_gap:.17g}\n",
        f"- maximum ground_manifold_width: {max_width:.17g}\n",
        f"- minimum gap_ratio: {min_ratio:.17g}\n",
        f"- lowest three states remain isolated from higher states: {isolated}\n",
        f"- low-energy branches approximately reconnect after 2*pi: {closed}\n\n",
        "No many-body Chern number, entanglement spectrum, PETSc/SLEPc backend, or FCI claim was added.\n",
    ]
    path.write_text("".join(lines), encoding="ascii")


def resolve_runner(args: argparse.Namespace) -> None:
    if args.runner.exists():
        return
    fallback = Path("ed_cpp/build/run_spectrum")
    if fallback.exists():
        args.runner = fallback
        return
    resolved = shutil.which(str(args.runner))
    if resolved is not None:
        args.runner = Path(resolved)


def main() -> None:
    args = parse_args()
    resolve_runner(args)
    spectrum_rows: list[dict[str, object]] = []
    gap_rows: list[dict[str, object]] = []
    for theta_index, theta in enumerate(theta_values(args.num_theta)):
        theta1 = theta if args.theta_direction == "theta1" else 0.0
        theta2 = theta if args.theta_direction == "theta2" else 0.0
        run_checked(export_command(args, theta1, theta2, theta_index))
        run_checked(spectrum_command(args, theta_index))
        csv_path = spectrum_csv_for_theta(args.output_dir, theta_index)
        summary_path = summary_path_for_csv(csv_path)
        if summary_path.exists():
            summary = parse_summary(summary_path)
            failed = int(summary.get("failed_sectors", "0"))
            if failed != 0:
                raise RuntimeError(f"{summary_path} reports failed_sectors={failed}")
        levels = sorted_global_levels(csv_path)
        spectrum_rows.extend(spectrum_summary_rows(theta_index, theta1, theta2, levels, 12))
        gap_rows.append(gap_summary_row(theta_index, theta1, theta2, levels))

    write_csv(args.output_dir / "flux_spectrum_summary.csv", SPECTRUM_COLUMNS, spectrum_rows)
    write_csv(args.output_dir / "flux_gap_summary.csv", GAP_COLUMNS, gap_rows)
    write_report(args.output_dir / "flux_report.md", args, gap_rows, spectrum_rows)


if __name__ == "__main__":
    main()
