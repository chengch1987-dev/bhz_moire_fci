#!/usr/bin/env python3
"""Generate a QWZ projected twist grid and run coefficient-basis many-body Chern diagnostics."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path("figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--Ntheta", type=int, default=5)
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
    parser.add_argument("--manifold-size", type=int, default=3)
    parser.add_argument("--num-eigs-per-sector", type=int, default=10)
    parser.add_argument("--ncv", type=int, default=40)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--exporter", type=Path, default=Path("scripts/export_qwz_projected_interaction_for_ed.py"))
    parser.add_argument("--orbital-overlap-exporter", type=Path, default=Path("scripts/export_qwz_twist_orbital_overlaps_for_ed.py"))
    parser.add_argument("--chern-executable", "--runner", dest="chern_executable", type=Path, default=Path("ed_cpp/build/run_manybody_chern"))
    parser.add_argument("--overlap-mode", choices=["coefficient", "physical", "both"], default="coefficient")
    parser.add_argument("--orbital-overlap-csv", type=Path, default=None)
    parser.add_argument("--dry-run-manifest-only", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.Ntheta < 2:
        raise ValueError("--Ntheta must be at least 2")
    if args.manifold_size <= 0:
        raise ValueError("--manifold-size must be positive")


def theta_value(index: int, Ntheta: int) -> float:
    return 2.0 * math.pi * index / Ntheta


def input_prefix(output_dir: Path, Ntheta: int, i: int, j: int) -> Path:
    return output_dir / "inputs" / f"Ntheta{Ntheta}" / f"theta_{i:03d}_{j:03d}" / "qwz_projected"


def manifest_path(output_dir: Path, Ntheta: int) -> Path:
    return output_dir / f"chern_manifest_Ntheta{Ntheta}.csv"


def output_prefix(output_dir: Path, Ntheta: int, mode: str) -> Path:
    suffix = "_physical" if mode == "physical" else ""
    return output_dir / f"chern_Ntheta{Ntheta}{suffix}"


def export_command(args: argparse.Namespace, i: int, j: int) -> list[str]:
    theta1 = theta_value(i, args.Ntheta)
    theta2 = theta_value(j, args.Ntheta)
    return [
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
        "--alpha",
        f"{args.alpha:.17g}",
        "--strength",
        f"{args.strength:.17g}",
        "--theta1",
        f"{theta1:.17g}",
        "--theta2",
        f"{theta2:.17g}",
        "--flatten-band",
        "--output-prefix",
        str(input_prefix(args.output_dir, args.Ntheta, i, j)),
    ]


def write_manifest(args: argparse.Namespace) -> Path:
    path = manifest_path(args.output_dir, args.Ntheta)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=["i", "j", "theta1", "theta2", "one_body_path", "two_body_path"], lineterminator="\n")
        writer.writeheader()
        for j in range(args.Ntheta):
            for i in range(args.Ntheta):
                prefix = input_prefix(args.output_dir, args.Ntheta, i, j)
                writer.writerow(
                    {
                        "i": i,
                        "j": j,
                        "theta1": f"{theta_value(i, args.Ntheta):.17g}",
                        "theta2": f"{theta_value(j, args.Ntheta):.17g}",
                        "one_body_path": str(prefix.with_name(prefix.name + "_one_body.csv")),
                        "two_body_path": str(prefix.with_name(prefix.name + "_two_body.csv")),
                    }
                )
    return path


def orbital_overlap_path(args: argparse.Namespace) -> Path:
    if args.orbital_overlap_csv is not None:
        return args.orbital_overlap_csv
    return args.output_dir / f"qwz_twist_orbital_overlaps_Ntheta{args.Ntheta}.csv"


def orbital_overlap_command(args: argparse.Namespace, output: Path) -> list[str]:
    return [
        sys.executable,
        str(args.orbital_overlap_exporter),
        "--Ntheta",
        str(args.Ntheta),
        "--N1",
        str(args.N1),
        "--N2",
        str(args.N2),
        "--m",
        f"{args.m:.17g}",
        "--aM",
        str(args.aM),
        "--V0",
        f"{args.V0:.17g}",
        "--band",
        str(args.band),
        "--output",
        str(output),
    ]


def chern_command(args: argparse.Namespace, manifest: Path, mode: str, orbital_csv: Path | None = None) -> list[str]:
    cmd = [
        str(args.chern_executable),
        "--N1",
        str(args.N1),
        "--N2",
        str(args.N2),
        "--Ne",
        str(args.Ne),
        "--manifest",
        str(manifest),
        "--manifold-size",
        str(args.manifold_size),
        "--output-prefix",
        str(output_prefix(args.output_dir, args.Ntheta, mode)),
        "--num-eigs-per-sector",
        str(args.num_eigs_per_sector),
        "--ncv",
        str(args.ncv),
        "--max-iter",
        str(args.max_iter),
        "--tol",
        f"{args.tol:.17g}",
    ]
    cmd.extend(["--overlap-mode", mode])
    if mode == "physical":
        if orbital_csv is None:
            raise ValueError("physical mode requires an orbital-overlap CSV path")
        cmd.extend(["--orbital-overlap-csv", str(orbital_csv)])
    return cmd


def resolve_chern_executable(args: argparse.Namespace) -> None:
    if args.chern_executable.exists():
        return
    fallback = Path("ed_cpp/build/run_manybody_chern")
    if fallback.exists():
        args.chern_executable = fallback
        return
    resolved = shutil.which(str(args.chern_executable))
    if resolved is not None:
        args.chern_executable = Path(resolved)


def run_checked(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    validate_args(args)
    for j in range(args.Ntheta):
        for i in range(args.Ntheta):
            run_checked(export_command(args, i, j))
    manifest = write_manifest(args)
    if args.dry_run_manifest_only:
        print(f"wrote {manifest}")
        return
    resolve_chern_executable(args)
    modes = ["coefficient", "physical"] if args.overlap_mode == "both" else [args.overlap_mode]
    orbital_csv = None
    if "physical" in modes:
        orbital_csv = orbital_overlap_path(args)
        run_checked(orbital_overlap_command(args, orbital_csv))
    for mode in modes:
        run_checked(chern_command(args, manifest, mode, orbital_csv))


if __name__ == "__main__":
    main()
