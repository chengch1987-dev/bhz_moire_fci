#!/usr/bin/env python3
"""Plot projected-QWZ flux spectral-flow diagnostics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--gap-csv", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def theta_fraction(row: dict[str, str]) -> float:
    theta1 = float(row["theta1"])
    theta2 = float(row["theta2"])
    return max(abs(theta1), abs(theta2)) / (2.0 * np.pi)


def save_figure(fig: plt.Figure, prefix: Path) -> list[Path]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = [prefix.with_suffix(".png"), prefix.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path, dpi=180 if path.suffix == ".png" else None)
    plt.close(fig)
    return paths


def plot_spectrum(summary_rows: list[dict[str, str]], output_prefix: Path) -> list[Path]:
    e0_theta0 = min(float(row["energy"]) for row in summary_rows if int(row["theta_index"]) == 0)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    levels = sorted({int(row["global_level"]) for row in summary_rows})
    for level in levels:
        rows = sorted([row for row in summary_rows if int(row["global_level"]) == level], key=lambda row: int(row["theta_index"]))
        x = [theta_fraction(row) for row in rows]
        y = [float(row["energy"]) - e0_theta0 for row in rows]
        ax.plot(x, y, marker="o", ms=3.0, lw=1.0, color="tab:blue", alpha=0.65)
    ax.set_xlabel(r"$\theta/(2\pi)$")
    ax.set_ylabel(r"$E - E_0(\theta=0)$")
    ax.set_title("Flux spectral flow")
    ax.grid(color="0.85", lw=0.8)
    fig.tight_layout()
    return save_figure(fig, output_prefix.with_name(output_prefix.name + "_spectrum_flow"))


def plot_gaps(gap_rows: list[dict[str, str]], output_prefix: Path) -> list[Path]:
    rows = sorted(gap_rows, key=lambda row: int(row["theta_index"]))
    x = [theta_fraction(row) for row in rows]
    width = [float(row["ground_manifold_width"]) for row in rows]
    gap = [float(row["gap_after_three"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(x, width, marker="o", ms=3.5, label="ground manifold width")
    ax.plot(x, gap, marker="s", ms=3.5, label="gap after three")
    ax.set_xlabel(r"$\theta/(2\pi)$")
    ax.set_ylabel("energy")
    ax.set_title("Flux gap diagnostics")
    ax.grid(color="0.85", lw=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    return save_figure(fig, output_prefix.with_name(output_prefix.name + "_gaps"))


def plot_gap_ratio(gap_rows: list[dict[str, str]], output_prefix: Path) -> list[Path]:
    rows = sorted(gap_rows, key=lambda row: int(row["theta_index"]))
    x = [theta_fraction(row) for row in rows]
    ratio = [float(row["gap_ratio"]) for row in rows]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.plot(x, ratio, marker="o", ms=3.5, color="tab:green")
    ax.set_xlabel(r"$\theta/(2\pi)$")
    ax.set_ylabel("gap ratio")
    ax.set_title("Flux gap ratio")
    ax.grid(color="0.85", lw=0.8)
    fig.tight_layout()
    return save_figure(fig, output_prefix.with_name(output_prefix.name + "_gap_ratio"))


def main() -> None:
    args = parse_args()
    summary_rows = read_rows(args.summary_csv)
    gap_rows = read_rows(args.gap_csv)
    plot_spectrum(summary_rows, args.output_prefix)
    plot_gaps(gap_rows, args.output_prefix)
    plot_gap_ratio(gap_rows, args.output_prefix)


if __name__ == "__main__":
    main()
