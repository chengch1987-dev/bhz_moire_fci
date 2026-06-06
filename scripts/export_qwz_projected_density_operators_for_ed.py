#!/usr/bin/env python3
"""Export projected QWZ one-band density operators for C++ ED diagnostics."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from export_qwz_projected_interaction_for_ed import (
    DEFAULT_AM,
    DEFAULT_BAND,
    DEFAULT_M,
    DEFAULT_V0,
    compute_band_grid,
    form_factor_hermiticity_error,
    index,
    lambda_signed,
    validate_form_factors,
    wrapped_transfer,
)
from bhzmoire.supercell_topology import supercell_sewing_matrices


@dataclass(frozen=True)
class DensityExportResult:
    terms: list[tuple[int, int, int, int, complex]]
    summary: dict[str, float | int | str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N1", type=int, required=True)
    parser.add_argument("--N2", type=int, required=True)
    parser.add_argument("--m", type=float, default=DEFAULT_M)
    parser.add_argument("--aM", type=int, default=DEFAULT_AM)
    parser.add_argument("--V0", type=float, default=DEFAULT_V0)
    parser.add_argument("--band", type=int, default=DEFAULT_BAND)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def build_density_export(
    *,
    N1: int,
    N2: int,
    m: float = DEFAULT_M,
    aM: int = DEFAULT_AM,
    V0: float = DEFAULT_V0,
    band: int = DEFAULT_BAND,
) -> DensityExportResult:
    if N1 <= 0 or N2 <= 0:
        raise ValueError("N1 and N2 must be positive")

    _, vectors = compute_band_grid(N1=N1, N2=N2, m=m, aM=aM, V0=V0, band=band)
    sx, sy = supercell_sewing_matrices(aM)
    validate_form_factors(vectors, sx, sy)

    terms: list[tuple[int, int, int, int, complex]] = []
    lambda_abs: list[float] = []
    zero_q_error = 0.0

    for k2 in range(N2):
        for k1 in range(N1):
            zero_q_error = max(zero_q_error, abs(lambda_signed(vectors, k1, k2, 0, 0, sx, sy) - 1.0))

    for q2 in range(N2):
        for q1 in range(N1):
            if q1 == 0 and q2 == 0:
                continue
            q1s = wrapped_transfer(q1, N1)
            q2s = wrapped_transfer(q2, N2)
            for k2 in range(N2):
                for k1 in range(N1):
                    b = index(k1, k2, N1)
                    a = index((k1 + q1) % N1, (k2 + q2) % N2, N1)
                    amp = lambda_signed(vectors, k1, k2, q1s, q2s, sx, sy)
                    if not np.isfinite(amp.real) or not np.isfinite(amp.imag):
                        raise ValueError("Non-finite projected density amplitude generated")
                    lambda_abs.append(abs(amp))
                    terms.append((q1, q2, a, b, complex(amp)))

    q_count = N1 * N2 - 1
    expected_terms = N1 * N2 * q_count
    if len(terms) != expected_terms:
        raise RuntimeError(f"density term count mismatch: expected {expected_terms}, got {len(terms)}")

    lambda_abs_array = np.asarray(lambda_abs, dtype=float)
    summary: dict[str, float | int | str] = {
        "model": "qwz_projected_density",
        "m": float(m),
        "aM": int(aM),
        "V0": float(V0),
        "band": int(band),
        "N1": int(N1),
        "N2": int(N2),
        "Norb": int(N1 * N2),
        "q_vectors": int(q_count),
        "terms": int(len(terms)),
        "zero_q_excluded": "true",
        "lambda_zero_q_error": float(zero_q_error),
        "form_factor_hermiticity_error": float(form_factor_hermiticity_error(vectors, sx, sy)),
        "lambda_abs_min": float(np.min(lambda_abs_array)),
        "lambda_abs_max": float(np.max(lambda_abs_array)),
        "lambda_abs_mean": float(np.mean(lambda_abs_array)),
    }
    return DensityExportResult(terms, summary)


def write_density_outputs(prefix: Path, result: DensityExportResult, *, metadata: dict[str, object]) -> tuple[Path, Path]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = prefix.with_name(prefix.name + "_density_ops.csv")
    summary_path = prefix.with_name(prefix.name + "_density_ops_summary.txt")

    with csv_path.open("w", newline="", encoding="ascii") as handle:
        for key, value in metadata.items():
            handle.write(f"# {key}={value}\n")
        handle.write("# rho_q=sum_k lambda(k,q) d_{k+q}^dagger d_k\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["q1", "q2", "a", "b", "re", "im"])
        for q1, q2, a, b, amp in result.terms:
            writer.writerow([q1, q2, a, b, f"{amp.real:.17g}", f"{amp.imag:.17g}"])

    with summary_path.open("w", encoding="ascii") as handle:
        for key, value in result.summary.items():
            handle.write(f"{key}={value}\n")

    return csv_path, summary_path


def main() -> None:
    args = parse_args()
    result = build_density_export(N1=args.N1, N2=args.N2, m=args.m, aM=args.aM, V0=args.V0, band=args.band)
    metadata = {
        "model": "qwz_projected_density",
        "m": f"{args.m:.17g}",
        "aM": args.aM,
        "V0": f"{args.V0:.17g}",
        "band": args.band,
        "N1": args.N1,
        "N2": args.N2,
        "index_convention": "index=k1+N1*k2",
        "rho_q": "sum_k lambda(k,q) d_{k+q}^dagger d_k",
    }
    write_density_outputs(args.output_prefix, result, metadata=metadata)


if __name__ == "__main__":
    main()
