#!/usr/bin/env python3
"""Compare theta1 and theta2 projected-QWZ flux gap diagnostics."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path


ENERGY_COLUMNS = ("E0", "E1", "E2", "E3")
REQUIRED_COLUMNS = {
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
}


@dataclass(frozen=True)
class FluxDiagnostics:
    label: str
    num_theta: int
    min_gap_after_three: float
    max_ground_manifold_width: float
    min_gap_ratio: float
    endpoint_return_error_lowest4: float
    isolated: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theta1-gap-csv", type=Path, required=True)
    parser.add_argument("--theta2-gap-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_gap_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"missing gap CSV: {path}")
    with path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"empty gap CSV: {path}")
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"{path} is missing required columns: {missing_text}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"gap CSV has no data rows: {path}")
    return sorted(rows, key=lambda row: int(row["theta_index"]))


def endpoint_return_error_lowest4(rows: list[dict[str, str]]) -> float:
    first = rows[0]
    last = rows[-1]
    return max(abs(float(first[column]) - float(last[column])) for column in ENERGY_COLUMNS)


def diagnostics(label: str, rows: list[dict[str, str]]) -> FluxDiagnostics:
    gaps = [float(row["gap_after_three"]) for row in rows]
    widths = [float(row["ground_manifold_width"]) for row in rows]
    ratios = [float(row["gap_ratio"]) for row in rows]
    return FluxDiagnostics(
        label=label,
        num_theta=len(rows),
        min_gap_after_three=min(gaps),
        max_ground_manifold_width=max(widths),
        min_gap_ratio=min(ratios),
        endpoint_return_error_lowest4=endpoint_return_error_lowest4(rows),
        isolated=all(gap > 0.0 for gap in gaps),
    )


def format_diagnostics(item: FluxDiagnostics) -> list[str]:
    return [
        f"- {item.label} theta points: {item.num_theta}\n",
        f"- {item.label} min gap_after_three: {item.min_gap_after_three:.17g}\n",
        f"- {item.label} max ground_manifold_width: {item.max_ground_manifold_width:.17g}\n",
        f"- {item.label} min gap_ratio: {item.min_gap_ratio:.17g}\n",
        f"- {item.label} endpoint return error, lowest 4: {item.endpoint_return_error_lowest4:.17g}\n",
        f"- {item.label} three-state manifold isolated: {item.isolated}\n",
    ]


def write_report(path: Path, theta1: FluxDiagnostics, theta2: FluxDiagnostics) -> None:
    both_isolated = theta1.isolated and theta2.isolated
    lines = [
        "# QWZ Flux Direction Comparison\n\n",
        "This compares spectral-flow gap diagnostics only. No FCI claim is made.\n\n",
        "## Theta1\n\n",
        *format_diagnostics(theta1),
        "\n## Theta2\n\n",
        *format_diagnostics(theta2),
        "\n## Combined\n\n",
        f"- both directions keep the three-state manifold isolated: {both_isolated}\n",
        "No many-body Chern number, entanglement spectrum, PETSc/SLEPc backend, or FCI claim was added.\n",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="ascii")


def main() -> None:
    args = parse_args()
    theta1 = diagnostics("theta1", read_gap_rows(args.theta1_gap_csv))
    theta2 = diagnostics("theta2", read_gap_rows(args.theta2_gap_csv))
    write_report(args.output, theta1, theta2)


if __name__ == "__main__":
    main()
