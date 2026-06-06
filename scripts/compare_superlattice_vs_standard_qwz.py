#!/usr/bin/env python3
"""Compare superlattice-QWZ toy ED diagnostics against standard-QWZ controls."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--superlattice-scan-summary", type=Path, default=Path("figures/ed/scan_qwz_projected/scan_summary.csv"))
    parser.add_argument("--superlattice-flux-theta1-gap", type=Path, default=Path("figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10/flux_gap_summary.csv"))
    parser.add_argument("--superlattice-flux-theta2-gap", type=Path, default=Path("figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10_theta2/flux_gap_summary.csv"))
    parser.add_argument("--standard-scan-summary", type=Path, default=Path("figures/ed/control_standard_qwz/scan_summary.csv"))
    parser.add_argument("--standard-flux-theta1-gap", type=Path, default=Path("figures/ed/control_standard_qwz/flux_theta1/flux_gap_summary.csv"))
    parser.add_argument("--standard-flux-theta2-gap", type=Path, default=Path("figures/ed/control_standard_qwz/flux_theta2/flux_gap_summary.csv"))
    parser.add_argument("--output", type=Path, default=Path("figures/ed/control_standard_qwz/superlattice_vs_standard_qwz_report.md"))
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"missing input CSV: {path}")
    with path.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"input CSV has no rows: {path}")
    return rows


def finite_float(row: dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, ValueError):
        return float("-inf")


def best_scan_row(rows: list[dict[str, str]], *, N1: int | None = None, N2: int | None = None, Ne: int | None = None) -> dict[str, str]:
    candidates = rows
    if N1 is not None and N2 is not None and Ne is not None:
        candidates = [row for row in rows if int(row["N1"]) == N1 and int(row["N2"]) == N2 and int(row["Ne"]) == Ne]
        if not candidates:
            candidates = rows
    return max(candidates, key=lambda row: finite_float(row, "gap_ratio"))


def min_gap_ratio(rows: list[dict[str, str]]) -> float:
    return min(float(row["gap_ratio"]) for row in rows)


def min_gap_after_three(rows: list[dict[str, str]]) -> float:
    return min(float(row["gap_after_three"]) for row in rows)


def max_width(rows: list[dict[str, str]]) -> float:
    return max(float(row["ground_manifold_width"]) for row in rows)


def performance_label(standard_ratio: float, super_ratio: float) -> str:
    if standard_ratio > 1.1 * super_ratio:
        return "better"
    if standard_ratio < 0.9 * super_ratio:
        return "worse"
    return "similarly"


def describe_row(row: dict[str, str]) -> str:
    parts = [
        f"{row.get('N1')}x{row.get('N2')} Ne={row.get('Ne')}",
        row.get("band_mode", ""),
        row.get("interaction", ""),
        f"alpha={row.get('alpha')}",
    ]
    if "q_length_scale" in row:
        parts.append(f"q_length_scale={row.get('q_length_scale')}")
    return " ".join(part for part in parts if part)


def main() -> None:
    args = parse_args()
    super_scan = read_csv(args.superlattice_scan_summary)
    standard_scan = read_csv(args.standard_scan_summary)
    super_best = best_scan_row(super_scan, N1=3, N2=6, Ne=6)
    standard_best = best_scan_row(standard_scan, N1=3, N2=6, Ne=6)
    super_theta1 = read_csv(args.superlattice_flux_theta1_gap)
    super_theta2 = read_csv(args.superlattice_flux_theta2_gap)
    standard_theta1 = read_csv(args.standard_flux_theta1_gap)
    standard_theta2 = read_csv(args.standard_flux_theta2_gap)

    super_best_ratio = float(super_best["gap_ratio"])
    standard_best_ratio = float(standard_best["gap_ratio"])
    label = performance_label(standard_best_ratio, super_best_ratio)
    lines = [
        "# Superlattice vs Standard QWZ Control\n\n",
        "This is a novelty/control comparison. It does not make an FCI claim because no many-body Chern number has been computed.\n\n",
        "## Best 3x6 Spectrum Scans\n\n",
        f"- superlattice best 3x6: {describe_row(super_best)}, gap_ratio={super_best['gap_ratio']}, width={super_best['ground_manifold_width']}, gap={super_best['gap_after_three']}\n",
        f"- standard-QWZ best 3x6: {describe_row(standard_best)}, gap_ratio={standard_best['gap_ratio']}, width={standard_best['ground_manifold_width']}, gap={standard_best['gap_after_three']}\n\n",
        "## Flux Gap Ratios\n\n",
        f"- superlattice theta1 min gap_ratio: {min_gap_ratio(super_theta1):.17g}\n",
        f"- superlattice theta2 min gap_ratio: {min_gap_ratio(super_theta2):.17g}\n",
        f"- standard-QWZ theta1 min gap_ratio: {min_gap_ratio(standard_theta1):.17g}\n",
        f"- standard-QWZ theta2 min gap_ratio: {min_gap_ratio(standard_theta2):.17g}\n\n",
        "## Flux Gap/Width Details\n\n",
        f"- standard-QWZ theta1 min gap_after_three: {min_gap_after_three(standard_theta1):.17g}, max width: {max_width(standard_theta1):.17g}\n",
        f"- standard-QWZ theta2 min gap_after_three: {min_gap_after_three(standard_theta2):.17g}, max width: {max_width(standard_theta2):.17g}\n",
        f"- superlattice theta1 min gap_after_three: {min_gap_after_three(super_theta1):.17g}, max width: {max_width(super_theta1):.17g}\n",
        f"- superlattice theta2 min gap_after_three: {min_gap_after_three(super_theta2):.17g}, max width: {max_width(super_theta2):.17g}\n\n",
        "## Assessment\n\n",
        f"- ordinary QWZ performs {label} than the superlattice toy candidate by best spectrum-scan gap ratio.\n",
    ]
    if label == "worse":
        lines.append("- The superlattice result appears nontrivial as a toy mechanism relative to this ordinary-QWZ control, but this remains below the threshold for an FCI claim.\n")
    elif label == "similarly":
        lines.append("- The ordinary-QWZ control is comparable, so the superlattice result is less clearly novel at this diagnostic level.\n")
    else:
        lines.append("- The ordinary-QWZ control is stronger by this diagnostic, so the superlattice toy result should be treated mainly as code validation unless later diagnostics distinguish it.\n")
    lines.append("\nNo many-body Chern number, entanglement spectrum, PETSc/SLEPc backend, or FCI claim was added.\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(lines), encoding="ascii")


if __name__ == "__main__":
    main()
