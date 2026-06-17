#!/usr/bin/env python3
"""Independent brute-force benchmark for direct interspin ED matrix data."""

from __future__ import annotations

import csv
import itertools
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
N1 = 2
N2 = 3
NORB = N1 * N2
NUP = 2
NDOWN = 2
DIRECT_CSV = REPO_ROOT / "data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_2x3_interspin_ud.csv"
CPP_EXPORTER = REPO_ROOT / "ed_cpp/build/export_interspin_direct_matrix"
CPP_MATRIX = REPO_ROOT / "analysis/interspin_convention_audit/interspin_direct_cpp_matrix_2x3.csv"


@dataclass(frozen=True)
class InterspinTerm:
    up_create: int
    up_annihilate: int
    down_create: int
    down_annihilate: int
    amplitude: complex


def bit(p: int) -> int:
    return 1 << p


def popcount(x: int) -> int:
    return x.bit_count()


def occupied(state: int, p: int) -> bool:
    return bool(state & bit(p))


def combinations_as_bits(norb: int, n_particles: int) -> list[int]:
    states = []
    for occ in itertools.combinations(range(norb), n_particles):
        state = 0
        for p in occ:
            state |= bit(p)
        states.append(state)
    return sorted(states)


def spinful_basis(norb: int, nup: int, ndown: int) -> list[tuple[int, int]]:
    up_states = combinations_as_bits(norb, nup)
    down_states = combinations_as_bits(norb, ndown)
    return [(up, down) for up in up_states for down in down_states]


def annihilate_spinless(state: int, p: int) -> tuple[bool, int, int]:
    if not occupied(state, p):
        return False, state, 0
    below = popcount(state & (bit(p) - 1))
    sign = -1 if below % 2 else 1
    return True, state & ~bit(p), sign


def create_spinless(state: int, p: int) -> tuple[bool, int, int]:
    if occupied(state, p):
        return False, state, 0
    below = popcount(state & (bit(p) - 1))
    sign = -1 if below % 2 else 1
    return True, state | bit(p), sign


def annihilate_up(state: tuple[int, int], p: int) -> tuple[bool, tuple[int, int], int]:
    valid, up, sign = annihilate_spinless(state[0], p)
    return valid, (up, state[1]) if valid else state, sign


def create_up(state: tuple[int, int], p: int) -> tuple[bool, tuple[int, int], int]:
    valid, up, sign = create_spinless(state[0], p)
    return valid, (up, state[1]) if valid else state, sign


def annihilate_down(state: tuple[int, int], p: int) -> tuple[bool, tuple[int, int], int]:
    valid, down, sign = annihilate_spinless(state[1], p)
    if not valid:
        return False, state, 0
    spinful_sign = (-1 if popcount(state[0]) % 2 else 1) * sign
    return True, (state[0], down), spinful_sign


def create_down(state: tuple[int, int], p: int) -> tuple[bool, tuple[int, int], int]:
    valid, down, sign = create_spinless(state[1], p)
    if not valid:
        return False, state, 0
    spinful_sign = (-1 if popcount(state[0]) % 2 else 1) * sign
    return True, (state[0], down), spinful_sign


def apply_interspin_term(state: tuple[int, int], term: InterspinTerm) -> tuple[bool, tuple[int, int], int]:
    sign_total = 1
    valid, state, sign = annihilate_down(state, term.down_annihilate)
    if not valid:
        return False, state, 0
    sign_total *= sign
    valid, state, sign = create_down(state, term.down_create)
    if not valid:
        return False, state, 0
    sign_total *= sign
    valid, state, sign = annihilate_up(state, term.up_annihilate)
    if not valid:
        return False, state, 0
    sign_total *= sign
    valid, state, sign = create_up(state, term.up_create)
    if not valid:
        return False, state, 0
    sign_total *= sign
    return True, state, sign_total


def read_direct_terms(path: Path) -> list[InterspinTerm]:
    terms = []
    with path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(line for line in handle if not line.startswith("#"))
        for row in reader:
            terms.append(
                InterspinTerm(
                    int(row["up_create"]),
                    int(row["up_annihilate"]),
                    int(row["down_create"]),
                    int(row["down_annihilate"]),
                    complex(float(row["re"]), float(row["im"])),
                )
            )
    return terms


def hermitian_complete(raw_terms: list[InterspinTerm], tol: float = 1e-14) -> list[InterspinTerm]:
    values: dict[tuple[int, int, int, int], complex] = {}
    for term in raw_terms:
        key = (term.up_create, term.up_annihilate, term.down_create, term.down_annihilate)
        adjoint = (term.up_annihilate, term.up_create, term.down_annihilate, term.down_create)
        values[key] = values.get(key, 0.0j) + 0.5 * term.amplitude
        values[adjoint] = values.get(adjoint, 0.0j) + 0.5 * term.amplitude.conjugate()
    return [
        InterspinTerm(*key, amplitude)
        for key, amplitude in sorted(values.items())
        if abs(amplitude) > tol
    ]


def build_matrix(basis: list[tuple[int, int]], terms: list[InterspinTerm]) -> np.ndarray:
    index = {state: i for i, state in enumerate(basis)}
    matrix = np.zeros((len(basis), len(basis)), dtype=np.complex128)
    for col, state in enumerate(basis):
        for term in terms:
            valid, final_state, sign = apply_interspin_term(state, term)
            if valid:
                row = index.get(final_state)
                if row is not None:
                    matrix[row, col] += term.amplitude * sign
    return matrix


def hermiticity_error(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(matrix - matrix.conj().T)))


def count_nonzero(matrix: np.ndarray, tol: float = 1e-14) -> int:
    return int(np.count_nonzero(np.abs(matrix) > tol))


def read_cpp_matrix(path: Path) -> np.ndarray:
    with path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(line for line in handle if not line.startswith("#"))
        rows = []
        max_index = -1
        for row in reader:
            i = int(row["row"])
            j = int(row["col"])
            value = complex(float(row["re"]), float(row["im"]))
            rows.append((i, j, value))
            max_index = max(max_index, i, j)
    matrix = np.zeros((max_index + 1, max_index + 1), dtype=np.complex128)
    for i, j, value in rows:
        matrix[i, j] = value
    return matrix


def run_cpp_exporter() -> None:
    if not CPP_EXPORTER.exists():
        raise FileNotFoundError(f"missing C++ exporter: {CPP_EXPORTER}")
    subprocess.run([str(CPP_EXPORTER)], check=True)


def analytic_density_test() -> tuple[float, int, int]:
    norb = 4
    basis = spinful_basis(norb, 1, 1)
    U = 2.75
    p_up = 1
    p_down = 2
    matrix = build_matrix(
        basis,
        [InterspinTerm(p_up, p_up, p_down, p_down, U + 0.0j)],
    )
    failures = 0
    occupied_hits = 0
    for idx, state in enumerate(basis):
        expected = U if occupied(state[0], p_up) and occupied(state[1], p_down) else 0.0
        if expected == U:
            occupied_hits += 1
        if abs(matrix[idx, idx] - expected) > 1e-12:
            failures += 1
        offdiag = np.array(matrix[idx], copy=True)
        offdiag[idx] = 0.0
        if np.max(np.abs(offdiag)) > 1e-12:
            failures += 1
    return float(np.max(np.abs(np.diag(matrix))) if occupied_hits else 0.0), occupied_hits, failures


def main() -> None:
    basis = spinful_basis(NORB, NUP, NDOWN)
    raw_terms = read_direct_terms(DIRECT_CSV)
    direct_terms = hermitian_complete(raw_terms)
    python_matrix = build_matrix(basis, direct_terms)

    run_cpp_exporter()
    cpp_matrix = read_cpp_matrix(CPP_MATRIX)
    if cpp_matrix.shape != python_matrix.shape:
        raise RuntimeError(f"matrix shape mismatch: python={python_matrix.shape}, cpp={cpp_matrix.shape}")

    max_diff = float(np.max(np.abs(python_matrix - cpp_matrix)))
    py_herm = hermiticity_error(python_matrix)
    cpp_herm = hermiticity_error(cpp_matrix)
    analytic_max_diag, analytic_hits, analytic_failures = analytic_density_test()

    print("interspin_direct_benchmark_system=2x3_Nup2_Ndown2")
    print(f"comparison=full_space")
    print(f"dimension={python_matrix.shape[0]}")
    print(f"direct_raw_rows={len(raw_terms)}")
    print(f"direct_hermitian_completed_terms={len(direct_terms)}")
    print(f"python_nonzero_entries={count_nonzero(python_matrix)}")
    print(f"cpp_nonzero_entries={count_nonzero(cpp_matrix)}")
    print(f"python_hermiticity_error={py_herm:.17g}")
    print(f"cpp_hermiticity_error={cpp_herm:.17g}")
    print(f"max_python_cpp_matrix_difference={max_diff:.17g}")
    print(f"analytic_density_U=2.75")
    print(f"analytic_density_max_diagonal={analytic_max_diag:.17g}")
    print(f"analytic_density_occupied_hits={analytic_hits}")
    print(f"analytic_density_failures={analytic_failures}")

    if max_diff > 1e-12:
        raise SystemExit("Python/C++ matrix mismatch exceeds tolerance")
    if py_herm > 1e-12 or cpp_herm > 1e-12:
        raise SystemExit("Hermiticity error exceeds tolerance")
    if analytic_failures != 0 or abs(analytic_max_diag - 2.75) > 1e-12:
        raise SystemExit("analytic density normalization test failed")


if __name__ == "__main__":
    main()
