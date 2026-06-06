#!/usr/bin/env python3
"""Check whether QWZ projected ED exports vary under boundary twists."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORTER_PATH = REPO_ROOT / "scripts" / "export_qwz_projected_interaction_for_ed.py"
DEFAULT_OUTPUT_DIR = Path("figures/ed/twist_sanity_qwz")
DELTA_THRESHOLD = 1e-12


def load_exporter():
    spec = importlib.util.spec_from_file_location("export_qwz_projected_interaction_for_ed", EXPORTER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["export_qwz_projected_interaction_for_ed"] = module
    if spec.loader is None:
        raise RuntimeError(f"Could not load exporter from {EXPORTER_PATH}")
    spec.loader.exec_module(module)
    return module


exporter = load_exporter()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N1", type=int, default=3)
    parser.add_argument("--N2", type=int, default=6)
    parser.add_argument("--Ne", type=int, default=6)
    parser.add_argument("--m", type=float, default=-1.3)
    parser.add_argument("--aM", type=int, default=8)
    parser.add_argument("--V0", type=float, default=0.85)
    parser.add_argument("--band", type=int, default=83)
    parser.add_argument("--theta-list", default="0,0.5*pi,pi,1.5*pi,2*pi")
    parser.add_argument("--direction", choices=["theta1", "theta2", "diagonal"], default="theta2")
    parser.add_argument("--interaction", choices=["gaussian", "constant"], default="gaussian")
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--band-mode", choices=["flat", "dispersive"], default="flat")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--drop-tolerance", type=float, default=exporter.DEFAULT_DROP_TOLERANCE)
    return parser.parse_args()


def parse_theta_value(text: str) -> float:
    allowed_names = {"pi": math.pi}
    try:
        return float(eval(text, {"__builtins__": {}}, allowed_names))
    except Exception as err:
        raise ValueError(f"invalid theta value {text!r}") from err


def parse_theta_list(text: str) -> list[float]:
    values = [parse_theta_value(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("--theta-list must contain at least one value")
    return values


def twist_components(direction: str, theta: float) -> tuple[float, float]:
    if direction == "theta1":
        return theta, 0.0
    if direction == "theta2":
        return 0.0, theta
    if direction == "diagonal":
        return theta, theta
    raise ValueError(f"unsupported direction: {direction}")


def amplitude_dict_one_body(terms: list[tuple[int, int, complex]]) -> dict[tuple[int, int], complex]:
    return {(a, b): amp for a, b, amp in terms}


def amplitude_dict_two_body(terms: list[tuple[int, int, int, int, complex]]) -> dict[tuple[int, int, int, int], complex]:
    return {(a, b, c, d): amp for a, b, c, d, amp in terms}


def delta_stats(reference: dict[tuple[int, ...], complex], current: dict[tuple[int, ...], complex]) -> tuple[float, float, float, int]:
    keys = sorted(set(reference).union(current))
    if not keys:
        return 0.0, 0.0, 0.0, 0
    deltas = np.asarray([current.get(key, 0.0) - reference.get(key, 0.0) for key in keys], dtype=complex)
    reference_values = np.asarray([reference.get(key, 0.0) for key in keys], dtype=complex)
    abs_deltas = np.abs(deltas)
    rms = float(np.sqrt(np.mean(abs_deltas * abs_deltas)))
    ref_rms = float(np.sqrt(np.mean(np.abs(reference_values) ** 2)))
    relative_rms = rms / ref_rms if ref_rms > 0.0 else 0.0
    return float(np.max(abs_deltas)), rms, relative_rms, int(np.count_nonzero(abs_deltas > DELTA_THRESHOLD))


def lambda_zero_q_error(form_factors: np.ndarray) -> float:
    return float(np.max(np.abs(form_factors[:, :, 0, 0] - 1.0)))


def export_for_theta(args: argparse.Namespace, theta: float, theta_index: int):
    theta1, theta2 = twist_components(args.direction, theta)
    result = exporter.build_export(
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
        theta1=theta1,
        theta2=theta2,
        include_dispersion=args.band_mode == "dispersive",
        drop_tolerance=args.drop_tolerance,
    )
    prefix = args.output_dir / "exports" / args.direction / f"theta_{theta_index:03d}" / "qwz_projected"
    metadata = {
        "model": "qwz_projected_oneband",
        "m": f"{args.m:.17g}",
        "aM": args.aM,
        "V0": f"{args.V0:.17g}",
        "band": args.band,
        "theta1": f"{theta1:.17g}",
        "theta2": f"{theta2:.17g}",
        "direction": args.direction,
        "N1": args.N1,
        "N2": args.N2,
        "Ne": args.Ne,
        "index_convention": "idx=k1+N1*k2",
        "momentum_convention": "twisted reduced BZ momenta",
    }
    exporter.write_outputs(prefix, result, metadata=metadata)
    return result


CSV_COLUMNS = [
    "theta_index",
    "theta",
    "theta1",
    "theta2",
    "max_abs_delta_one_body",
    "rms_delta_one_body",
    "max_abs_delta_two_body",
    "rms_delta_two_body",
    "relative_rms_delta_two_body",
    "changed_two_body_gt_1e-12",
    "form_factor_hermiticity_error",
    "lambda_zero_q_error",
]


def row_for_theta(args: argparse.Namespace, theta: float, theta_index: int, reference, current) -> dict[str, object]:
    one_max, one_rms, _one_rel, _one_changed = delta_stats(
        amplitude_dict_one_body(reference.one_body_terms),
        amplitude_dict_one_body(current.one_body_terms),
    )
    two_max, two_rms, two_rel, two_changed = delta_stats(
        amplitude_dict_two_body(reference.two_body_terms),
        amplitude_dict_two_body(current.two_body_terms),
    )
    theta1, theta2 = twist_components(args.direction, theta)
    return {
        "theta_index": theta_index,
        "theta": f"{theta:.17g}",
        "theta1": f"{theta1:.17g}",
        "theta2": f"{theta2:.17g}",
        "max_abs_delta_one_body": f"{one_max:.17g}",
        "rms_delta_one_body": f"{one_rms:.17g}",
        "max_abs_delta_two_body": f"{two_max:.17g}",
        "rms_delta_two_body": f"{two_rms:.17g}",
        "relative_rms_delta_two_body": f"{two_rel:.17g}",
        "changed_two_body_gt_1e-12": two_changed,
        "form_factor_hermiticity_error": f"{float(current.summary['form_factor_hermiticity_error']):.17g}",
        "lambda_zero_q_error": f"{lambda_zero_q_error(current.form_factors):.17g}",
    }


def write_variation_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_variation_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(handle))


def direction_summary(rows: list[dict[str, str]]) -> dict[str, float | bool]:
    nonzero = [row for row in rows if abs(float(row["theta"])) > 1e-14]
    if not nonzero:
        nonzero = rows
    max_two_body = max(float(row["max_abs_delta_two_body"]) for row in nonzero)
    max_rel = max(float(row["relative_rms_delta_two_body"]) for row in nonzero)
    changed = max(int(row["changed_two_body_gt_1e-12"]) for row in nonzero)
    return {
        "max_abs_delta_two_body": max_two_body,
        "max_relative_rms_delta_two_body": max_rel,
        "max_changed_two_body_gt_1e-12": changed,
        "changes_hamiltonian": max_two_body > DELTA_THRESHOLD and changed > 0,
    }


def write_report(output_dir: Path) -> None:
    loaded: dict[str, list[dict[str, str]]] = {}
    for direction in ("theta1", "theta2", "diagonal"):
        path = output_dir / f"{direction}_variation.csv"
        if path.exists():
            loaded[direction] = read_variation_csv(path)

    lines = [
        "# QWZ Twist Hamiltonian Sanity Check\n\n",
        "This checks exported projected Hamiltonian variation under twists. No many-body Chern number, standard-QWZ control, entanglement spectrum, PETSc/SLEPc backend, or FCI claim is included.\n\n",
    ]
    summaries: dict[str, dict[str, float | bool]] = {}
    for direction, rows in loaded.items():
        summary = direction_summary(rows)
        summaries[direction] = summary
        lines.extend(
            [
                f"## {direction}\n\n",
                f"- max |delta two-body| over nonzero twists: {summary['max_abs_delta_two_body']:.17g}\n",
                f"- max relative RMS delta two-body over nonzero twists: {summary['max_relative_rms_delta_two_body']:.17g}\n",
                f"- max changed two-body amplitudes above {DELTA_THRESHOLD:g}: {summary['max_changed_two_body_gt_1e-12']}\n",
                f"- projected Hamiltonian changes: {summary['changes_hamiltonian']}\n\n",
            ]
        )

    theta1_changes = bool(summaries.get("theta1", {}).get("changes_hamiltonian", False))
    theta2_changes = bool(summaries.get("theta2", {}).get("changes_hamiltonian", False))
    diagonal_changes = bool(summaries.get("diagonal", {}).get("changes_hamiltonian", False))
    lines.extend(
        [
            "## Interpretation\n\n",
            f"- Does theta1 change the projected Hamiltonian? {theta1_changes if 'theta1' in summaries else 'not computed'}\n",
            f"- Does theta2 change the projected Hamiltonian? {theta2_changes if 'theta2' in summaries else 'not computed'}\n",
        ]
    )
    if "theta2" in summaries:
        if theta2_changes:
            lines.append("- The near-flat theta2 spectrum is not explained by an unchanged exported Hamiltonian; the two-body matrix elements do change, so this points to spectral insensitivity within this finite projected problem.\n")
        else:
            lines.append("- The near-flat theta2 spectrum is consistent with the exported Hamiltonian barely changing under theta2.\n")
    else:
        lines.append("- The theta2 near-flat spectrum cannot be assessed until theta2 variation is computed.\n")
    if "diagonal" in summaries:
        lines.append(f"- Does diagonal twist change the projected Hamiltonian? {diagonal_changes}. A diagonal spectral-flow scan was not run by this diagnostic.\n")
    else:
        lines.append("- Diagonal twist variation was not computed. A diagonal spectral-flow scan would require extending the flux scanner to set theta1=theta2.\n")
    (output_dir / "twist_sanity_report.md").write_text("".join(lines), encoding="ascii")


def main() -> None:
    args = parse_args()
    thetas = parse_theta_list(args.theta_list)
    if abs(thetas[0]) > 1e-14:
        raise ValueError("--theta-list must start with 0 so the baseline is explicit")

    results = [export_for_theta(args, theta, theta_index) for theta_index, theta in enumerate(thetas)]
    reference = results[0]
    rows = [row_for_theta(args, theta, theta_index, reference, result) for theta_index, (theta, result) in enumerate(zip(thetas, results))]
    write_variation_csv(args.output_dir / f"{args.direction}_variation.csv", rows)
    write_report(args.output_dir)


if __name__ == "__main__":
    main()
