#!/usr/bin/env python3
"""Export exact QWZ supercell one-band dispersion samples for C++ ED tests."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from bhzmoire.supercell import diagonalize_spin_up_qwz_supercell, spin_up_qwz_supercell_dimension


DEFAULT_M = -1.3
DEFAULT_AM = 8
DEFAULT_V0 = 0.85
DEFAULT_BAND = 83

CSV_COLUMNS = ["index", "k1", "k2", "kx", "ky", "energy"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N1", type=int, required=True)
    parser.add_argument("--N2", type=int, required=True)
    parser.add_argument("--Ne", type=int, required=True)
    parser.add_argument("--m", type=float, default=DEFAULT_M)
    parser.add_argument("--aM", type=int, default=DEFAULT_AM)
    parser.add_argument("--V0", type=float, default=DEFAULT_V0)
    parser.add_argument("--band", type=int, default=DEFAULT_BAND)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def dispersion_rows(
    *,
    N1: int,
    N2: int,
    m: float = DEFAULT_M,
    aM: int = DEFAULT_AM,
    V0: float = DEFAULT_V0,
    band: int = DEFAULT_BAND,
) -> list[dict[str, float | int]]:
    """Return dispersion rows ordered by index = k1 + N1*k2.

    The ED torus samples the reduced supercell Brillouin zone at
    kx = 2*pi*k1/(N1*aM), ky = 2*pi*k2/(N2*aM).  This is the same
    physical reduced-zone coordinate used by the exact folded supercell
    Hamiltonian, whose reduced periods are 2*pi/aM.
    """

    validate_inputs(N1=N1, N2=N2, aM=aM, band=band)
    rows: list[dict[str, float | int]] = []
    for k2 in range(N2):
        for k1 in range(N1):
            index = k1 + N1 * k2
            kx = 2.0 * np.pi * k1 / (N1 * aM)
            ky = 2.0 * np.pi * k2 / (N2 * aM)
            energy = float(
                diagonalize_spin_up_qwz_supercell(kx, ky, m, aM, V0, subset_by_index=(band, band))[0]
            )
            rows.append({"index": index, "k1": k1, "k2": k2, "kx": kx, "ky": ky, "energy": energy})
    return rows


def write_csv(
    path: Path,
    rows: list[dict[str, float | int]],
    *,
    N1: int,
    N2: int,
    Ne: int,
    m: float,
    aM: int,
    V0: float,
    band: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        handle.write("# model=qwz_supercell\n")
        handle.write(f"# m={m:.17g}\n")
        handle.write(f"# aM={aM}\n")
        handle.write(f"# V0={V0:.17g}\n")
        handle.write(f"# band={band}\n")
        handle.write(f"# N1={N1}\n")
        handle.write(f"# N2={N2}\n")
        handle.write(f"# Ne={Ne}\n")
        handle.write("# momentum_convention=kx=2*pi*k1/(N1*aM),ky=2*pi*k2/(N2*aM)\n")
        handle.write("# index_convention=index=k1+N1*k2\n")
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "index": int(row["index"]),
                    "k1": int(row["k1"]),
                    "k2": int(row["k2"]),
                    "kx": f"{float(row['kx']):.17g}",
                    "ky": f"{float(row['ky']):.17g}",
                    "energy": f"{float(row['energy']):.17g}",
                }
            )


def validate_inputs(*, N1: int, N2: int, aM: int, band: int) -> None:
    if N1 <= 0 or N2 <= 0:
        raise ValueError("N1 and N2 must be positive")
    dim = spin_up_qwz_supercell_dimension(aM)
    if not 0 <= band < dim:
        raise ValueError(f"band must be in [0, {dim}), got {band}")


def main() -> None:
    args = parse_args()
    rows = dispersion_rows(N1=args.N1, N2=args.N2, m=args.m, aM=args.aM, V0=args.V0, band=args.band)
    write_csv(
        args.output,
        rows,
        N1=args.N1,
        N2=args.N2,
        Ne=args.Ne,
        m=args.m,
        aM=args.aM,
        V0=args.V0,
        band=args.band,
    )


if __name__ == "__main__":
    main()
