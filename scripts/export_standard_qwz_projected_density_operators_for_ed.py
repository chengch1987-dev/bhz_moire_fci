#!/usr/bin/env python3
"""Export projected ordinary-QWZ density operators for C++ ED diagnostics."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from export_standard_qwz_projected_interaction_for_ed import (
    DEFAULT_M,
    band_chern_number,
    compute_band_grid,
    form_factor_hermiticity_error,
    index,
    lambda_signed,
    lambda_zero_q_error,
    validate_form_factors,
    wrapped_transfer,
)


@dataclass(frozen=True)
class DensityExportResult:
    terms: list[tuple[int, int, int, int, complex]]
    summary: dict[str, float | int | str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N1", type=int, required=True)
    parser.add_argument("--N2", type=int, required=True)
    parser.add_argument("--m", type=float, default=DEFAULT_M)
    parser.add_argument("--band", choices=["lower", "upper"], default="lower")
    parser.add_argument("--theta1", type=float, default=0.0)
    parser.add_argument("--theta2", type=float, default=0.0)
    parser.add_argument("--output-prefix", type=Path, required=True)
    return parser.parse_args()


def build_density_export(
    *,
    N1: int,
    N2: int,
    m: float = DEFAULT_M,
    band: str = "lower",
    theta1: float = 0.0,
    theta2: float = 0.0,
) -> DensityExportResult:
    if N1 <= 0 or N2 <= 0:
        raise ValueError("N1 and N2 must be positive")

    _energies, vectors = compute_band_grid(N1=N1, N2=N2, m=m, band=band, theta1=theta1, theta2=theta2)
    validate_form_factors(vectors)

    terms: list[tuple[int, int, int, int, complex]] = []
    lambda_abs: list[float] = []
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
                    amp = lambda_signed(vectors, k1, k2, q1s, q2s)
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
        "model": "standard_qwz_projected_density",
        "m": float(m),
        "band": band,
        "band_chern_fhs_nk31": float(band_chern_number(m, band, nk=31)),
        "N1": int(N1),
        "N2": int(N2),
        "Norb": int(N1 * N2),
        "theta1": float(theta1),
        "theta2": float(theta2),
        "q_vectors": int(q_count),
        "terms": int(len(terms)),
        "zero_q_excluded": "true",
        "lambda_zero_q_error": float(lambda_zero_q_error(vectors)),
        "form_factor_hermiticity_error": float(form_factor_hermiticity_error(vectors)),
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
    result = build_density_export(N1=args.N1, N2=args.N2, m=args.m, band=args.band, theta1=args.theta1, theta2=args.theta2)
    metadata = {
        "model": "standard_qwz_projected_density",
        "m": f"{args.m:.17g}",
        "band": args.band,
        "theta1": f"{args.theta1:.17g}",
        "theta2": f"{args.theta2:.17g}",
        "N1": args.N1,
        "N2": args.N2,
        "index_convention": "idx=k1+N1*k2",
        "rho_q": "sum_k lambda(k,q) d_{k+q}^dagger d_k",
    }
    write_density_outputs(args.output_prefix, result, metadata=metadata)


if __name__ == "__main__":
    main()
