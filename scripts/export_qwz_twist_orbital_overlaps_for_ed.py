#!/usr/bin/env python3
"""Export single-particle active-band orbital overlaps on a QWZ twist grid."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORTER_PATH = REPO_ROOT / "scripts" / "export_qwz_projected_interaction_for_ed.py"
DEFAULT_OUTPUT = Path("figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/qwz_twist_orbital_overlaps_Ntheta5.csv")


def load_projected_exporter():
    spec = importlib.util.spec_from_file_location("export_qwz_projected_interaction_for_ed", EXPORTER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["export_qwz_projected_interaction_for_ed"] = module
    if spec.loader is None:
        raise RuntimeError(f"Could not load {EXPORTER_PATH}")
    spec.loader.exec_module(module)
    return module


projected = load_projected_exporter()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--Ntheta", type=int, default=5)
    parser.add_argument("--N1", type=int, default=3)
    parser.add_argument("--N2", type=int, default=6)
    parser.add_argument("--m", type=float, default=-1.3)
    parser.add_argument("--aM", type=int, default=8)
    parser.add_argument("--V0", type=float, default=0.85)
    parser.add_argument("--band", type=int, default=83)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def index(k1: int, k2: int, N1: int) -> int:
    return k1 + N1 * k2


def theta_value(i: int, Ntheta: int) -> float:
    return 2.0 * np.pi * i / Ntheta


def compute_vectors(args: argparse.Namespace) -> dict[tuple[int, int], np.ndarray]:
    grids = {}
    for j in range(args.Ntheta):
        for i in range(args.Ntheta):
            _energies, vectors = projected.compute_band_grid(
                N1=args.N1,
                N2=args.N2,
                m=args.m,
                aM=args.aM,
                V0=args.V0,
                band=args.band,
                theta1=theta_value(i, args.Ntheta),
                theta2=theta_value(j, args.Ntheta),
            )
            grids[(i, j)] = vectors
    return grids


def target_unwrapped(k1: int, k2: int, direction: int, boundary: bool) -> tuple[int, int]:
    if not boundary:
        return k1, k2
    if direction == 1:
        return k1 + 1, k2
    if direction == 2:
        return k1, k2 + 1
    raise ValueError("direction must be 1 or 2")


def validate_rows(rows: list[dict[str, object]], *, Ntheta: int, Norb: int) -> dict[str, object]:
    abs_values = []
    boundary_links = 0
    all_permutations = True
    for j in range(Ntheta):
        for i in range(Ntheta):
            for direction in (1, 2):
                link_rows = [row for row in rows if int(row["i"]) == i and int(row["j"]) == j and int(row["dir"]) == direction]
                if len(link_rows) != Norb:
                    raise RuntimeError(f"link ({i},{j},dir={direction}) has {len(link_rows)} rows, expected {Norb}")
                sources = [int(row["source_orb"]) for row in link_rows]
                targets = [int(row["target_orb"]) for row in link_rows]
                if sorted(sources) != list(range(Norb)) or sorted(targets) != list(range(Norb)):
                    all_permutations = False
                if any(str(row["is_boundary"]) == "1" for row in link_rows):
                    boundary_links += 1
                abs_values.extend(abs(complex(float(row["re"]), float(row["im"]))) for row in link_rows)
    arr = np.asarray(abs_values, dtype=float)
    return {
        "links": 2 * Ntheta * Ntheta,
        "boundary_links": boundary_links,
        "all_link_maps_are_permutations": all_permutations,
        "overlap_abs_min": float(np.min(arr)),
        "overlap_abs_max": float(np.max(arr)),
        "overlap_abs_mean": float(np.mean(arr)),
    }


def build_rows(args: argparse.Namespace) -> list[dict[str, object]]:
    sx, sy = projected.supercell_sewing_matrices(args.aM)
    grids = compute_vectors(args)
    rows: list[dict[str, object]] = []
    for j in range(args.Ntheta):
        for i in range(args.Ntheta):
            for direction in (1, 2):
                next_i = (i + 1) % args.Ntheta if direction == 1 else i
                next_j = (j + 1) % args.Ntheta if direction == 2 else j
                boundary = (direction == 1 and i == args.Ntheta - 1) or (direction == 2 and j == args.Ntheta - 1)
                source_vectors = grids[(i, j)]
                target_vectors = grids[(next_i, next_j)]
                for k2 in range(args.N2):
                    for k1 in range(args.N1):
                        source_orb = index(k1, k2, args.N1)
                        target_k1_unwrapped, target_k2_unwrapped = target_unwrapped(k1, k2, direction, boundary)
                        target_orb = index(target_k1_unwrapped % args.N1, target_k2_unwrapped % args.N2, args.N1)
                        source = projected.shifted_vector(source_vectors, k1, k2, sx, sy)
                        target = projected.shifted_vector(target_vectors, target_k1_unwrapped, target_k2_unwrapped, sx, sy)
                        overlap = complex(np.vdot(source, target))
                        if not np.isfinite(overlap.real) or not np.isfinite(overlap.imag):
                            raise ValueError("non-finite orbital overlap generated")
                        rows.append(
                            {
                                "i": i,
                                "j": j,
                                "dir": direction,
                                "source_orb": source_orb,
                                "target_orb": target_orb,
                                "re": f"{overlap.real:.17g}",
                                "im": f"{overlap.imag:.17g}",
                                "is_boundary": 1 if boundary else 0,
                            }
                        )
    return rows


def write_output(args: argparse.Namespace, rows: list[dict[str, object]], summary: dict[str, object]) -> None:
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="ascii") as handle:
        metadata = {
            "model": "qwz_twist_orbital_overlaps",
            "Ntheta": args.Ntheta,
            "N1": args.N1,
            "N2": args.N2,
            "m": f"{args.m:.17g}",
            "aM": args.aM,
            "V0": f"{args.V0:.17g}",
            "band": args.band,
            "convention": "source_orb_to_target_orb",
        }
        for key, value in metadata.items():
            handle.write(f"# {key}={value}\n")
        for key, value in summary.items():
            handle.write(f"# {key}={value}\n")
        writer = csv.DictWriter(handle, fieldnames=["i", "j", "dir", "source_orb", "target_orb", "re", "im", "is_boundary"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.Ntheta < 2:
        raise ValueError("--Ntheta must be at least 2")
    rows = build_rows(args)
    summary = validate_rows(rows, Ntheta=args.Ntheta, Norb=args.N1 * args.N2)
    write_output(args, rows, summary)


if __name__ == "__main__":
    main()
