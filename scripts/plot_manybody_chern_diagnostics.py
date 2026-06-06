#!/usr/bin/env python3
"""Plot many-body Chern grid diagnostics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-csv", type=Path, required=True)
    parser.add_argument("--plaquette-csv", type=Path, required=True)
    parser.add_argument("--link-csv", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def grid_shape(rows: list[dict[str, str]]) -> tuple[int, int]:
    return max(int(row["i"]) for row in rows) + 1, max(int(row["j"]) for row in rows) + 1


def grid_from_rows(rows: list[dict[str, str]], key: str) -> np.ndarray:
    n1, n2 = grid_shape(rows)
    grid = np.full((n2, n1), np.nan, dtype=float)
    for row in rows:
        grid[int(row["j"]), int(row["i"])] = float(row[key])
    return grid


def save_figure(fig: plt.Figure, prefix: Path) -> list[Path]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = [prefix.with_suffix(".png"), prefix.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path, dpi=180 if path.suffix == ".png" else None)
    plt.close(fig)
    return paths


def plot_heatmap(rows: list[dict[str, str]], key: str, title: str, output_prefix: Path, cmap: str = "viridis") -> list[Path]:
    grid = grid_from_rows(rows, key)
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    im = ax.imshow(grid, origin="lower", interpolation="nearest", aspect="equal", cmap=cmap)
    ax.set_xlabel("theta1 index")
    ax.set_ylabel("theta2 index")
    ax.set_title(title)
    ax.set_xticks(range(grid.shape[1]))
    ax.set_yticks(range(grid.shape[0]))
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return save_figure(fig, output_prefix)


def plot_link_histogram(rows: list[dict[str, str]], output_prefix: Path) -> list[Path]:
    values = np.asarray([float(row["abs_det"]) for row in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.hist(values, bins=min(30, max(5, len(values) // 2)), color="tab:blue", alpha=0.8)
    ax.set_xlabel(r"$|\det M_\mu|$")
    ax.set_ylabel("count")
    ax.set_title("Link determinant magnitudes")
    ax.grid(axis="y", color="0.85", lw=0.8)
    fig.tight_layout()
    return save_figure(fig, output_prefix)


def main() -> None:
    args = parse_args()
    grid_rows = read_rows(args.grid_csv)
    plaquette_rows = read_rows(args.plaquette_csv)
    link_rows = read_rows(args.link_csv)
    plot_heatmap(plaquette_rows, "berry_phase", "Plaquette Berry phase", args.output_prefix.with_name(args.output_prefix.name + "_plaquette_phase"), cmap="coolwarm")
    plot_heatmap(grid_rows, "gap_after_three", "Gap after three", args.output_prefix.with_name(args.output_prefix.name + "_gap_after_three"))
    plot_heatmap(grid_rows, "ground_manifold_width", "Ground manifold width", args.output_prefix.with_name(args.output_prefix.name + "_ground_width"))
    plot_heatmap(grid_rows, "gap_ratio", "Gap ratio", args.output_prefix.with_name(args.output_prefix.name + "_gap_ratio"))
    plot_link_histogram(link_rows, args.output_prefix.with_name(args.output_prefix.name + "_link_det_hist"))


if __name__ == "__main__":
    main()
