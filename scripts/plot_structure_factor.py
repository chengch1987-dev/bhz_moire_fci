#!/usr/bin/env python3
"""Plot projected-density structure factors from the C++ ED diagnostic runner."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--N1", type=int, required=True)
    parser.add_argument("--N2", type=int, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def make_plots(csv_path: Path, N1: int, N2: int, output_prefix: Path) -> list[Path]:
    rows = read_rows(csv_path)
    if not rows:
        raise ValueError("structure-factor CSV has no rows")

    outputs: list[Path] = []
    levels = sorted({int(row["level_index"]) for row in rows})
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    for level in levels:
        level_rows = [row for row in rows if int(row["level_index"]) == level]
        grid = np.full((N2, N1), np.nan, dtype=float)
        energy = float(level_rows[0]["energy"])
        K1 = int(level_rows[0]["K1"])
        K2 = int(level_rows[0]["K2"])
        for row in level_rows:
            grid[int(row["q2"]), int(row["q1"])] = float(row["Sq"])

        fig, ax = plt.subplots(figsize=(max(4.0, 0.6 * N1), max(4.0, 0.45 * N2)))
        im = ax.imshow(grid, origin="lower", interpolation="nearest", aspect="auto", cmap="viridis")
        ax.set_xlabel("q1")
        ax.set_ylabel("q2")
        ax.set_xticks(range(N1))
        ax.set_yticks(range(N2))
        ax.set_title(f"level {level}, K=({K1},{K2}), E={energy:.8g}")
        fig.colorbar(im, ax=ax, label="S(q)")
        fig.tight_layout()

        png = output_prefix.with_name(f"{output_prefix.name}_level{level}.png")
        pdf = output_prefix.with_name(f"{output_prefix.name}_level{level}.pdf")
        fig.savefig(png, dpi=180)
        fig.savefig(pdf)
        plt.close(fig)
        outputs.extend([png, pdf])

    return outputs


def main() -> None:
    args = parse_args()
    make_plots(args.csv, args.N1, args.N2, args.output_prefix)


if __name__ == "__main__":
    main()
