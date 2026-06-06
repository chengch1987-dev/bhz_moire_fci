#!/usr/bin/env python3
"""Plot low-energy ED levels grouped by momentum sector."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-levels-per-sector", type=int, default=10)
    return parser.parse_args()


def read_all_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def make_plot(csv_path: Path, output_prefix: Path, max_levels_per_sector: int) -> list[Path]:
    all_rows = read_all_rows(csv_path)
    rows = [row for row in all_rows if int(row["skipped"]) == 0]

    sectors = sorted({(int(row["K1"]), int(row["K2"])) for row in all_rows}, key=lambda item: (item[1], item[0]))
    sector_to_x = {sector: i for i, sector in enumerate(sectors)}

    fig, ax = plt.subplots(figsize=(max(6.0, 0.45 * len(sectors)), 4.5))
    if rows:
        energies = np.array([float(row["energy"]) for row in rows])
        e0 = float(np.min(energies))
        for row in rows:
            level = int(row["level_index"])
            if level >= max_levels_per_sector:
                continue
            sector = (int(row["K1"]), int(row["K2"]))
            x = sector_to_x[sector]
            y = float(row["energy"]) - e0
            ax.plot([x - 0.28, x + 0.28], [y, y], color="tab:blue", lw=1.2)
    else:
        ax.text(0.5, 0.5, "all sectors skipped by max-sector-dim", transform=ax.transAxes, ha="center", va="center")

    ax.set_xlabel("momentum sector (K1,K2)")
    ax.set_ylabel("E - E0")
    ax.set_xticks(range(len(sectors)))
    ax.set_xticklabels([f"{k1},{k2}" for k1, k2 in sectors], rotation=60, ha="right")
    ax.set_title(csv_path.stem)
    ax.grid(axis="y", color="0.85", lw=0.8)
    fig.tight_layout()

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    paths = [output_prefix.with_suffix(".png"), output_prefix.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path, dpi=180 if path.suffix == ".png" else None)
    plt.close(fig)
    return paths


def main() -> None:
    args = parse_args()
    make_plot(args.csv, args.output, args.max_levels_per_sector)


if __name__ == "__main__":
    main()
