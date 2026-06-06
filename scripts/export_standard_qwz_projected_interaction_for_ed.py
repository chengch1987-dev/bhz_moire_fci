#!/usr/bin/env python3
"""Export projected one-band ordinary-QWZ interaction terms for C++ ED."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bhzmoire.qzw import eigensystem_qwz, lower_band_vector
from bhzmoire.topology import fhs_chern_number


DEFAULT_M = -1.0
DEFAULT_STRENGTH = 1.0
DEFAULT_ALPHA = 10.0
DEFAULT_Q_LENGTH_SCALE = 1.0
DEFAULT_DROP_TOLERANCE = 1e-12


@dataclass(frozen=True)
class ExportResult:
    one_body_terms: list[tuple[int, int, complex]]
    two_body_terms: list[tuple[int, int, int, int, complex]]
    summary: dict[str, float | int | bool | str]
    form_factors: np.ndarray
    energies: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N1", type=int, required=True)
    parser.add_argument("--N2", type=int, required=True)
    parser.add_argument("--Ne", type=int, required=True)
    parser.add_argument("--m", type=float, default=DEFAULT_M)
    parser.add_argument("--band", choices=["lower", "upper"], default="lower")
    parser.add_argument("--interaction", choices=["constant", "gaussian"], default="gaussian")
    parser.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--q-length-scale", type=float, default=DEFAULT_Q_LENGTH_SCALE)
    parser.add_argument("--theta1", type=float, default=0.0)
    parser.add_argument("--theta2", type=float, default=0.0)
    parser.add_argument("--drop-tolerance", type=float, default=DEFAULT_DROP_TOLERANCE)
    parser.add_argument("--output-prefix", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--include-dispersion", dest="include_dispersion", action="store_true")
    group.add_argument("--flatten-band", dest="include_dispersion", action="store_false")
    parser.set_defaults(include_dispersion=True)
    return parser.parse_args()


def index(k1: int, k2: int, N1: int) -> int:
    return k1 + N1 * k2


def wrapped_transfer(q: int, N: int) -> int:
    return q if q <= N / 2 else q - N


def reduced_momentum(k1: float, k2: float, N1: int, N2: int) -> tuple[float, float]:
    return 2.0 * np.pi * k1 / N1, 2.0 * np.pi * k2 / N2


def band_index(band: str) -> int:
    if band == "lower":
        return 0
    if band == "upper":
        return 1
    raise ValueError(f"Unsupported band: {band}")


def selected_band_vector(kx: float, ky: float, m: float, band: str) -> np.ndarray:
    _values, vectors = eigensystem_qwz(kx, ky, m)
    return vectors[:, band_index(band)]


def compute_band_grid(
    *,
    N1: int,
    N2: int,
    m: float,
    band: str,
    theta1: float = 0.0,
    theta2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    validate_inputs(N1=N1, N2=N2)
    energies = np.empty((N1, N2), dtype=float)
    vectors = np.empty((N1, N2, 2), dtype=complex)
    phi1 = theta1 / (2.0 * np.pi)
    phi2 = theta2 / (2.0 * np.pi)
    chosen = band_index(band)
    for k1 in range(N1):
        for k2 in range(N2):
            kx, ky = reduced_momentum(k1 + phi1, k2 + phi2, N1, N2)
            values, eigvecs = eigensystem_qwz(kx, ky, m)
            energies[k1, k2] = float(values[chosen])
            vectors[k1, k2] = eigvecs[:, chosen] / np.linalg.norm(eigvecs[:, chosen])
    return energies, vectors


def lambda_signed(vectors: np.ndarray, k1: int, k2: int, dq1: int, dq2: int) -> complex:
    N1, N2 = vectors.shape[:2]
    source = vectors[k1 % N1, k2 % N2]
    target = vectors[(k1 + dq1) % N1, (k2 + dq2) % N2]
    return complex(np.vdot(target, source))


def signed_form_factor_grids(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    N1, N2 = vectors.shape[:2]
    lambda_plus = np.empty((N1, N2, N1, N2), dtype=complex)
    lambda_minus = np.empty((N1, N2, N1, N2), dtype=complex)
    for k1 in range(N1):
        for k2 in range(N2):
            for q1 in range(N1):
                for q2 in range(N2):
                    q1s = wrapped_transfer(q1, N1)
                    q2s = wrapped_transfer(q2, N2)
                    lambda_plus[k1, k2, q1, q2] = lambda_signed(vectors, k1, k2, q1s, q2s)
                    lambda_minus[k1, k2, q1, q2] = lambda_signed(vectors, k1, k2, -q1s, -q2s)
    return lambda_plus, lambda_minus


def gaussian_interaction(
    q1: int,
    q2: int,
    *,
    N1: int,
    N2: int,
    strength: float,
    alpha: float,
    q_length_scale: float,
) -> float:
    if q1 == 0 and q2 == 0:
        return 0.0
    q1w = wrapped_transfer(q1, N1)
    q2w = wrapped_transfer(q2, N2)
    qx = 2.0 * np.pi * q1w / (N1 * q_length_scale)
    qy = 2.0 * np.pi * q2w / (N2 * q_length_scale)
    return float(strength * np.exp(-alpha * (qx * qx + qy * qy)))


def interaction_value(
    interaction: str,
    q1: int,
    q2: int,
    *,
    N1: int,
    N2: int,
    strength: float,
    alpha: float,
    q_length_scale: float,
) -> float:
    if q1 == 0 and q2 == 0:
        return 0.0
    if interaction == "constant":
        return float(strength)
    if interaction == "gaussian":
        return gaussian_interaction(q1, q2, N1=N1, N2=N2, strength=strength, alpha=alpha, q_length_scale=q_length_scale)
    raise ValueError(f"Unsupported interaction: {interaction}")


def form_factor_hermiticity_error(vectors: np.ndarray) -> float:
    N1, N2 = vectors.shape[:2]
    max_error = 0.0
    for k1 in range(N1):
        for k2 in range(N2):
            for q1 in range(N1):
                for q2 in range(N2):
                    q1s = wrapped_transfer(q1, N1)
                    q2s = wrapped_transfer(q2, N2)
                    lhs = lambda_signed(vectors, k1, k2, q1s, q2s)
                    rhs = np.conj(lambda_signed(vectors, k1 + q1s, k2 + q2s, -q1s, -q2s))
                    max_error = max(max_error, abs(lhs - rhs))
    return float(max_error)


def lambda_zero_q_error(vectors: np.ndarray) -> float:
    N1, N2 = vectors.shape[:2]
    return float(max(abs(lambda_signed(vectors, k1, k2, 0, 0) - 1.0) for k1 in range(N1) for k2 in range(N2)))


def validate_form_factors(vectors: np.ndarray, tol: float = 1e-10) -> None:
    zero_error = lambda_zero_q_error(vectors)
    if zero_error > tol:
        raise ValueError(f"lambda(k,0) check failed: {zero_error:.3e}")
    herm_error = form_factor_hermiticity_error(vectors)
    if herm_error > tol:
        raise ValueError(f"lambda hermiticity check failed: {herm_error:.3e}")


def dense_bandwidth(m: float, band: str, nk: int = 51) -> float:
    values = []
    for kx in 2.0 * np.pi * np.arange(nk) / nk:
        for ky in 2.0 * np.pi * np.arange(nk) / nk:
            eigvals, _ = eigensystem_qwz(kx, ky, m)
            values.append(float(eigvals[band_index(band)]))
    arr = np.asarray(values)
    return float(np.max(arr) - np.min(arr))


def band_chern_number(m: float, band: str, nk: int = 31) -> float:
    if band == "lower":
        return float(fhs_chern_number(lambda kx, ky: lower_band_vector(kx, ky, m), nk=nk))
    return float(fhs_chern_number(lambda kx, ky: selected_band_vector(kx, ky, m, band), nk=nk))


def build_export(
    *,
    N1: int,
    N2: int,
    Ne: int,
    m: float = DEFAULT_M,
    band: str = "lower",
    interaction: str = "gaussian",
    strength: float = DEFAULT_STRENGTH,
    alpha: float = DEFAULT_ALPHA,
    q_length_scale: float = DEFAULT_Q_LENGTH_SCALE,
    theta1: float = 0.0,
    theta2: float = 0.0,
    include_dispersion: bool = True,
    drop_tolerance: float = DEFAULT_DROP_TOLERANCE,
) -> ExportResult:
    if interaction not in {"constant", "gaussian"}:
        raise ValueError(f"Unsupported interaction: {interaction}")
    if q_length_scale <= 0.0:
        raise ValueError("q_length_scale must be positive")
    if drop_tolerance < 0.0:
        raise ValueError("drop_tolerance must be nonnegative")
    if Ne < 0 or Ne > N1 * N2:
        raise ValueError("Ne must satisfy 0 <= Ne <= N1*N2")

    energies_grid, vectors = compute_band_grid(N1=N1, N2=N2, m=m, band=band, theta1=theta1, theta2=theta2)
    validate_form_factors(vectors)
    lambdas, lambdas_minus = signed_form_factor_grids(vectors)

    Norb = N1 * N2
    energies = np.empty(Norb, dtype=float)
    one_body_terms: list[tuple[int, int, complex]] = []
    for k2 in range(N2):
        for k1 in range(N1):
            idx = index(k1, k2, N1)
            energy = float(energies_grid[k1, k2])
            energies[idx] = energy
            if include_dispersion:
                one_body_terms.append((idx, idx, complex(energy, 0.0)))

    two_body_terms: list[tuple[int, int, int, int, complex]] = []
    dropped_terms = 0
    q0_removed = 0
    for d_k1 in range(N1):
        for d_k2 in range(N2):
            d = index(d_k1, d_k2, N1)
            for c_k1 in range(N1):
                for c_k2 in range(N2):
                    c = index(c_k1, c_k2, N1)
                    for q1 in range(N1):
                        for q2 in range(N2):
                            Vq = interaction_value(
                                interaction,
                                q1,
                                q2,
                                N1=N1,
                                N2=N2,
                                strength=strength,
                                alpha=alpha,
                                q_length_scale=q_length_scale,
                            )
                            if Vq == 0.0:
                                q0_removed += 1
                                continue
                            a = index((d_k1 + q1) % N1, (d_k2 + q2) % N2, N1)
                            b = index((c_k1 - q1) % N1, (c_k2 - q2) % N2, N1)
                            amp = 0.5 * Vq * lambdas[d_k1, d_k2, q1, q2] * lambdas_minus[c_k1, c_k2, q1, q2] / Norb
                            if not np.isfinite(amp.real) or not np.isfinite(amp.imag):
                                raise ValueError("Non-finite two-body amplitude generated")
                            if abs(amp) <= drop_tolerance:
                                dropped_terms += 1
                                continue
                            two_body_terms.append((a, b, c, d, complex(amp)))

    lambda_abs = np.abs(lambdas)
    summary: dict[str, float | int | bool | str] = {
        "model": "standard_qwz_projected_oneband",
        "m": float(m),
        "band": band,
        "band_chern_fhs_nk31": float(band_chern_number(m, band, nk=31)),
        "N1": int(N1),
        "N2": int(N2),
        "Ne": int(Ne),
        "Norb": int(Norb),
        "interaction": interaction,
        "strength": float(strength),
        "alpha": float(alpha),
        "q_length_scale": float(q_length_scale),
        "theta1": float(theta1),
        "theta2": float(theta2),
        "phi1": float(theta1 / (2.0 * np.pi)),
        "phi2": float(theta2 / (2.0 * np.pi)),
        "include_dispersion": bool(include_dispersion),
        "flatten_band": bool(not include_dispersion),
        "bandwidth_ed_grid": float(np.max(energies) - np.min(energies)),
        "bandwidth_dense_nk51": dense_bandwidth(m, band, nk=51),
        "lambda_zero_q_error": lambda_zero_q_error(vectors),
        "lambda_abs_min": float(np.min(lambda_abs)),
        "lambda_abs_max": float(np.max(lambda_abs)),
        "lambda_abs_mean": float(np.mean(lambda_abs)),
        "form_factor_hermiticity_error": form_factor_hermiticity_error(vectors),
        "one_body_terms": int(len(one_body_terms)),
        "two_body_terms": int(len(two_body_terms)),
        "drop_tolerance": float(drop_tolerance),
        "dropped_terms": int(dropped_terms),
        "q0_removed": bool(True),
        "q0_removed_terms": int(q0_removed),
    }
    return ExportResult(one_body_terms, two_body_terms, summary, lambdas, energies)


def write_outputs(prefix: Path, result: ExportResult, *, metadata: dict[str, object]) -> tuple[Path, Path, Path]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    one_body_path = prefix.with_name(prefix.name + "_one_body.csv")
    two_body_path = prefix.with_name(prefix.name + "_two_body.csv")
    summary_path = prefix.with_name(prefix.name + "_summary.txt")

    with one_body_path.open("w", newline="", encoding="ascii") as handle:
        write_metadata(handle, metadata)
        handle.write("# convention=amp*d_a^dagger*d_b\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["a", "b", "re", "im"])
        for a, b, amp in result.one_body_terms:
            writer.writerow([a, b, f"{amp.real:.17g}", f"{amp.imag:.17g}"])

    with two_body_path.open("w", newline="", encoding="ascii") as handle:
        write_metadata(handle, metadata)
        handle.write("# convention=amp*d_a^dagger*d_b^dagger*d_c*d_d\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["a", "b", "c", "d", "re", "im"])
        for a, b, c, d, amp in result.two_body_terms:
            writer.writerow([a, b, c, d, f"{amp.real:.17g}", f"{amp.imag:.17g}"])

    with summary_path.open("w", encoding="ascii") as handle:
        for key, value in result.summary.items():
            handle.write(f"{key}={value}\n")

    return one_body_path, two_body_path, summary_path


def write_metadata(handle, metadata: dict[str, object]) -> None:
    for key, value in metadata.items():
        handle.write(f"# {key}={value}\n")


def validate_inputs(*, N1: int, N2: int) -> None:
    if N1 <= 0 or N2 <= 0:
        raise ValueError("N1 and N2 must be positive")


def metadata_from_args(args: argparse.Namespace) -> dict[str, object]:
    return {
        "model": "standard_qwz_projected_oneband",
        "m": f"{args.m:.17g}",
        "band": args.band,
        "theta1": f"{args.theta1:.17g}",
        "theta2": f"{args.theta2:.17g}",
        "phi1": f"{args.theta1 / (2.0 * np.pi):.17g}",
        "phi2": f"{args.theta2 / (2.0 * np.pi):.17g}",
        "N1": args.N1,
        "N2": args.N2,
        "Ne": args.Ne,
        "q_length_scale": f"{args.q_length_scale:.17g}",
        "index_convention": "idx=k1+N1*k2",
        "momentum_convention": "kx=2*pi*(k1+theta1/(2*pi))/N1,ky=2*pi*(k2+theta2/(2*pi))/N2",
    }


def main() -> None:
    args = parse_args()
    result = build_export(
        N1=args.N1,
        N2=args.N2,
        Ne=args.Ne,
        m=args.m,
        band=args.band,
        interaction=args.interaction,
        strength=args.strength,
        alpha=args.alpha,
        q_length_scale=args.q_length_scale,
        theta1=args.theta1,
        theta2=args.theta2,
        include_dispersion=args.include_dispersion,
        drop_tolerance=args.drop_tolerance,
    )
    write_outputs(args.output_prefix, result, metadata=metadata_from_args(args))


if __name__ == "__main__":
    main()
