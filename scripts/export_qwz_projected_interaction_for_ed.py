#!/usr/bin/env python3
"""Export projected one-band QWZ interaction terms for small C++ ED checks."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.linalg

from bhzmoire.supercell import spin_up_qwz_supercell_dimension, spin_up_qwz_supercell_hamiltonian
from bhzmoire.supercell_topology import supercell_sewing_matrices


DEFAULT_M = -1.3
DEFAULT_AM = 8
DEFAULT_V0 = 0.85
DEFAULT_BAND = 83
DEFAULT_STRENGTH = 1.0
DEFAULT_ALPHA = 1.0
DEFAULT_DROP_TOLERANCE = 1e-12


@dataclass(frozen=True)
class ExportResult:
    one_body_terms: list[tuple[int, int, complex]]
    two_body_terms: list[tuple[int, int, int, int, complex]]
    interspin_ud_terms: list[tuple[int, int, int, int, complex]]
    summary: dict[str, float | int | bool | str]
    form_factors: np.ndarray
    energies: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N1", type=int, required=True)
    parser.add_argument("--N2", type=int, required=True)
    parser.add_argument("--Ne", type=int, required=True)
    parser.add_argument("--m", type=float, default=DEFAULT_M)
    parser.add_argument("--aM", type=int, default=DEFAULT_AM)
    parser.add_argument("--V0", type=float, default=DEFAULT_V0)
    parser.add_argument("--band", type=int, default=DEFAULT_BAND)
    parser.add_argument("--interaction", choices=["gaussian", "constant"], default="gaussian")
    parser.add_argument("--strength", type=float, default=DEFAULT_STRENGTH)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--theta1", type=float, default=0.0)
    parser.add_argument("--theta2", type=float, default=0.0)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--drop-tolerance", type=float, default=DEFAULT_DROP_TOLERANCE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--include-dispersion", dest="include_dispersion", action="store_true")
    group.add_argument("--flatten-band", dest="include_dispersion", action="store_false")
    parser.set_defaults(include_dispersion=True)
    return parser.parse_args()


def index(k1: int, k2: int, N1: int) -> int:
    return k1 + N1 * k2


def reduced_momentum(
    k1: float,
    k2: float,
    N1: int,
    N2: int,
    aM: int,
) -> tuple[float, float]:
    return 2.0 * np.pi * k1 / (N1 * aM), 2.0 * np.pi * k2 / (N2 * aM)


def compute_band_grid(
    *,
    N1: int,
    N2: int,
    m: float,
    aM: int,
    V0: float,
    band: int,
    theta1: float = 0.0,
    theta2: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    validate_inputs(N1=N1, N2=N2, aM=aM, band=band)
    dim = spin_up_qwz_supercell_dimension(aM)
    energies = np.empty((N1, N2), dtype=float)
    vectors = np.empty((N1, N2, dim), dtype=complex)

    phi1 = theta1 / (2.0 * np.pi)
    phi2 = theta2 / (2.0 * np.pi)
    for k1 in range(N1):
        for k2 in range(N2):
            kx, ky = reduced_momentum(k1 + phi1, k2 + phi2, N1, N2, aM)
            values, eigvecs = scipy.linalg.eigh(
                spin_up_qwz_supercell_hamiltonian(kx, ky, m, aM, V0),
                subset_by_index=(band, band),
            )
            energies[k1, k2] = float(values[0])
            vectors[k1, k2] = eigvecs[:, 0] / np.linalg.norm(eigvecs[:, 0])

    return energies, vectors


def shifted_vector(
    vectors: np.ndarray,
    k1_unwrapped: int,
    k2_unwrapped: int,
    sx: np.ndarray,
    sy: np.ndarray,
) -> np.ndarray:
    del sx, sy
    N1, N2 = vectors.shape[:2]
    wrapped_k1 = k1_unwrapped % N1
    wrapped_k2 = k2_unwrapped % N2
    shift_1 = (k1_unwrapped - wrapped_k1) // N1
    shift_2 = (k2_unwrapped - wrapped_k2) // N2

    # The exact supercell sewing matrices are folded-index permutations.
    # Sx^dagger and Sy^dagger correspond to negative rolls along folded n1,n2.
    dim = vectors.shape[-1]
    aM = int(round(np.sqrt(dim / 2)))
    if 2 * aM * aM != dim:
        raise ValueError(f"Cannot infer square supercell period from dimension {dim}")
    blocks = vectors[wrapped_k1, wrapped_k2].reshape(aM, aM, 2)
    shifted = np.roll(blocks, shift=-shift_1, axis=0)
    shifted = np.roll(shifted, shift=-shift_2, axis=1)
    return shifted.reshape(dim)


def form_factor_grid(vectors: np.ndarray, aM: int) -> np.ndarray:
    N1, N2 = vectors.shape[:2]
    sx, sy = supercell_sewing_matrices(aM)
    lambdas = np.empty((N1, N2, N1, N2), dtype=complex)

    for k1 in range(N1):
        for k2 in range(N2):
            source = vectors[k1, k2]
            for q1 in range(N1):
                for q2 in range(N2):
                    lambdas[k1, k2, q1, q2] = lambda_signed(
                        vectors,
                        k1,
                        k2,
                        wrapped_transfer(q1, N1),
                        wrapped_transfer(q2, N2),
                        sx,
                        sy,
                    )
    return lambdas


def signed_form_factor_grids(vectors: np.ndarray, aM: int) -> tuple[np.ndarray, np.ndarray]:
    N1, N2 = vectors.shape[:2]
    sx, sy = supercell_sewing_matrices(aM)
    lambda_plus = np.empty((N1, N2, N1, N2), dtype=complex)
    lambda_minus = np.empty((N1, N2, N1, N2), dtype=complex)
    for k1 in range(N1):
        for k2 in range(N2):
            for q1 in range(N1):
                for q2 in range(N2):
                    q1s = wrapped_transfer(q1, N1)
                    q2s = wrapped_transfer(q2, N2)
                    lambda_plus[k1, k2, q1, q2] = lambda_signed(vectors, k1, k2, q1s, q2s, sx, sy)
                    lambda_minus[k1, k2, q1, q2] = lambda_signed(vectors, k1, k2, -q1s, -q2s, sx, sy)
    return lambda_plus, lambda_minus


def lambda_signed(
    vectors: np.ndarray,
    k1: int,
    k2: int,
    dq1: int,
    dq2: int,
    sx: np.ndarray,
    sy: np.ndarray,
) -> complex:
    source = shifted_vector(vectors, k1, k2, sx, sy)
    target = shifted_vector(vectors, k1 + dq1, k2 + dq2, sx, sy)
    return complex(np.vdot(target, source))


def wrapped_transfer(q: int, N: int) -> int:
    return q if q <= N / 2 else q - N


def gaussian_interaction(q1: int, q2: int, *, N1: int, N2: int, aM: int, strength: float, alpha: float) -> float:
    if q1 == 0 and q2 == 0:
        return 0.0
    q1w = wrapped_transfer(q1, N1)
    q2w = wrapped_transfer(q2, N2)
    qx = 2.0 * np.pi * q1w / (N1 * aM)
    qy = 2.0 * np.pi * q2w / (N2 * aM)
    return float(strength * np.exp(-alpha * (qx * qx + qy * qy)))


def interaction_value(
    interaction: str,
    q1: int,
    q2: int,
    *,
    N1: int,
    N2: int,
    aM: int,
    strength: float,
    alpha: float,
) -> float:
    if q1 == 0 and q2 == 0:
        return 0.0
    if interaction == "constant":
        return float(strength)
    if interaction == "gaussian":
        return gaussian_interaction(q1, q2, N1=N1, N2=N2, aM=aM, strength=strength, alpha=alpha)
    raise ValueError(f"Unsupported interaction: {interaction}")


def build_export(
    *,
    N1: int,
    N2: int,
    Ne: int,
    m: float = DEFAULT_M,
    aM: int = DEFAULT_AM,
    V0: float = DEFAULT_V0,
    band: int = DEFAULT_BAND,
    interaction: str = "gaussian",
    strength: float = DEFAULT_STRENGTH,
    alpha: float = DEFAULT_ALPHA,
    theta1: float = 0.0,
    theta2: float = 0.0,
    include_dispersion: bool = True,
    drop_tolerance: float = DEFAULT_DROP_TOLERANCE,
) -> ExportResult:
    if interaction not in {"gaussian", "constant"}:
        raise ValueError(f"Unsupported interaction: {interaction}")
    if drop_tolerance < 0.0:
        raise ValueError("drop_tolerance must be nonnegative")
    if Ne < 0 or Ne > N1 * N2:
        raise ValueError("Ne must satisfy 0 <= Ne <= N1*N2")

    energies_grid, vectors = compute_band_grid(N1=N1, N2=N2, m=m, aM=aM, V0=V0, band=band, theta1=theta1, theta2=theta2)
    sx, sy = supercell_sewing_matrices(aM)
    validate_form_factors(vectors, sx, sy)
    lambdas, lambdas_minus = signed_form_factor_grids(vectors, aM)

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
    interspin_ud_terms: list[tuple[int, int, int, int, complex]] = []
    dropped_terms = 0
    dropped_interspin_ud_terms = 0
    q0_removed = 0
    for d_k1 in range(N1):
        for d_k2 in range(N2):
            d = index(d_k1, d_k2, N1)
            for c_k1 in range(N1):
                for c_k2 in range(N2):
                    c = index(c_k1, c_k2, N1)
                    for q1 in range(N1):
                        for q2 in range(N2):
                            q1s = wrapped_transfer(q1, N1)
                            q2s = wrapped_transfer(q2, N2)
                            Vq = interaction_value(
                                interaction,
                                q1,
                                q2,
                                N1=N1,
                                N2=N2,
                                aM=aM,
                                strength=strength,
                                alpha=alpha,
                            )
                            if Vq == 0.0:
                                q0_removed += 1
                                continue
                            a_k1 = (d_k1 + q1) % N1
                            a_k2 = (d_k2 + q2) % N2
                            b_k1 = (c_k1 - q1) % N1
                            b_k2 = (c_k2 - q2) % N2
                            a = index(a_k1, a_k2, N1)
                            b = index(b_k1, b_k2, N1)
                            amp = (
                                0.5
                                * Vq
                                * lambdas[d_k1, d_k2, q1, q2]
                                * lambdas_minus[c_k1, c_k2, q1, q2]
                                / Norb
                            )
                            if not np.isfinite(amp.real) or not np.isfinite(amp.imag):
                                raise ValueError("Non-finite two-body amplitude generated")
                            if abs(amp) <= drop_tolerance:
                                dropped_terms += 1
                                continue
                            two_body_terms.append((a, b, c, d, complex(amp)))

                            # Opposite-spin density-density transfer:
                            #   A d^dag_{a,up} d_{d,up} d^dag_{b,down} d_{c,down}
                            # with a=d+q and b=c-q. Opposite spins are
                            # distinguishable, so there is no same-spin
                            # exchange antisymmetrization and no 1/2 pair
                            # counting factor. The 1/Norb normalization matches
                            # the projected density convention used above.
                            interspin_amp = (
                                Vq
                                * lambdas[d_k1, d_k2, q1, q2]
                                * lambdas_minus[c_k1, c_k2, q1, q2]
                                / Norb
                            )
                            if abs(interspin_amp) <= drop_tolerance:
                                dropped_interspin_ud_terms += 1
                                continue
                            interspin_ud_terms.append((a, d, b, c, complex(interspin_amp)))

    lambda_abs = np.abs(lambdas)
    form_error = form_factor_hermiticity_error(vectors, sx, sy)
    summary: dict[str, float | int | bool | str] = {
        "model": "qwz_projected_oneband",
        "m": float(m),
        "aM": int(aM),
        "V0": float(V0),
        "band": int(band),
        "N1": int(N1),
        "N2": int(N2),
        "Ne": int(Ne),
        "Norb": int(Norb),
        "interaction": interaction,
        "strength": float(strength),
        "alpha": float(alpha),
        "theta1": float(theta1),
        "theta2": float(theta2),
        "phi1": float(theta1 / (2.0 * np.pi)),
        "phi2": float(theta2 / (2.0 * np.pi)),
        "include_dispersion": bool(include_dispersion),
        "flatten_band": bool(not include_dispersion),
        "bandwidth": float(np.max(energies) - np.min(energies)),
        "lambda_abs_min": float(np.min(lambda_abs)),
        "lambda_abs_max": float(np.max(lambda_abs)),
        "lambda_abs_mean": float(np.mean(lambda_abs)),
        "form_factor_hermiticity_error": float(form_error),
        "one_body_terms": int(len(one_body_terms)),
        "two_body_terms": int(len(two_body_terms)),
        "interspin_ud_terms": int(len(interspin_ud_terms)),
        "drop_tolerance": float(drop_tolerance),
        "dropped_terms": int(dropped_terms),
        "dropped_interspin_ud_terms": int(dropped_interspin_ud_terms),
        "q0_removed": bool(True),
        "q0_removed_terms": int(q0_removed),
    }
    return ExportResult(one_body_terms, two_body_terms, interspin_ud_terms, summary, lambdas, energies)


def form_factor_hermiticity_error(vectors: np.ndarray, sx: np.ndarray, sy: np.ndarray) -> float:
    N1, N2 = vectors.shape[:2]
    max_error = 0.0
    for k1 in range(N1):
        for k2 in range(N2):
            for q1 in range(N1):
                for q2 in range(N2):
                    q1s = wrapped_transfer(q1, N1)
                    q2s = wrapped_transfer(q2, N2)
                    lhs = lambda_signed(vectors, k1, k2, q1s, q2s, sx, sy)
                    rhs = np.conj(lambda_signed(vectors, k1 + q1s, k2 + q2s, -q1s, -q2s, sx, sy))
                    max_error = max(max_error, abs(lhs - rhs))
    return float(max_error)


def validate_form_factors(vectors: np.ndarray, sx: np.ndarray, sy: np.ndarray, tol: float = 1e-10) -> None:
    N1, N2 = vectors.shape[:2]
    zero_q_error = 0.0
    for k1 in range(N1):
        for k2 in range(N2):
            zero_q_error = max(zero_q_error, abs(lambda_signed(vectors, k1, k2, 0, 0, sx, sy) - 1.0))
    if zero_q_error > tol:
        raise ValueError(f"lambda(k,0) check failed: {zero_q_error:.3e}")
    herm_error = form_factor_hermiticity_error(vectors, sx, sy)
    if herm_error > tol:
        raise ValueError(f"lambda hermiticity check failed: {herm_error:.3e}")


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


def write_interspin_ud_csv(prefix: Path, result: ExportResult, *, metadata: dict[str, object]) -> Path:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    interspin_path = prefix.with_name(prefix.name + "_interspin_ud.csv")
    with interspin_path.open("w", newline="", encoding="ascii") as handle:
        write_metadata(handle, metadata)
        handle.write("# convention=amp*d_up_create,up^dagger*d_up_annihilate,up*d_down_create,down^dagger*d_down_annihilate,down\n")
        handle.write("# normalization=V(q)*Lambda_up(k_up,q)*Lambda_down(k_down,-q)/Norb\n")
        handle.write("# no_same_spin_exchange_antisymmetrization=true\n")
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["up_create", "up_annihilate", "down_create", "down_annihilate", "re", "im"])
        for up_create, up_annihilate, down_create, down_annihilate, amp in result.interspin_ud_terms:
            writer.writerow([
                up_create,
                up_annihilate,
                down_create,
                down_annihilate,
                f"{amp.real:.17g}",
                f"{amp.imag:.17g}",
            ])
    return interspin_path


def write_metadata(handle, metadata: dict[str, object]) -> None:
    for key, value in metadata.items():
        handle.write(f"# {key}={value}\n")


def validate_inputs(*, N1: int, N2: int, aM: int, band: int) -> None:
    if N1 <= 0 or N2 <= 0:
        raise ValueError("N1 and N2 must be positive")
    dim = spin_up_qwz_supercell_dimension(aM)
    if not 0 <= band < dim:
        raise ValueError(f"band must be in [0, {dim}), got {band}")


def main() -> None:
    args = parse_args()
    result = build_export(
        N1=args.N1,
        N2=args.N2,
        Ne=args.Ne,
        m=args.m,
        aM=args.aM,
        V0=args.V0,
        band=args.band,
        interaction=args.interaction,
        strength=args.strength,
        alpha=args.alpha,
        theta1=args.theta1,
        theta2=args.theta2,
        include_dispersion=args.include_dispersion,
        drop_tolerance=args.drop_tolerance,
    )
    metadata = {
        "model": "qwz_projected_oneband",
        "m": f"{args.m:.17g}",
        "aM": args.aM,
        "V0": f"{args.V0:.17g}",
        "band": args.band,
        "theta1": f"{args.theta1:.17g}",
        "theta2": f"{args.theta2:.17g}",
        "phi1": f"{args.theta1 / (2.0 * np.pi):.17g}",
        "phi2": f"{args.theta2 / (2.0 * np.pi):.17g}",
        "N1": args.N1,
        "N2": args.N2,
        "Ne": args.Ne,
        "index_convention": "idx=k1+N1*k2",
        "momentum_convention": "kx=2*pi*(k1+theta1/(2*pi))/(N1*aM),ky=2*pi*(k2+theta2/(2*pi))/(N2*aM)",
    }
    write_outputs(args.output_prefix, result, metadata=metadata)
    write_interspin_ud_csv(args.output_prefix, result, metadata=metadata)


if __name__ == "__main__":
    main()
