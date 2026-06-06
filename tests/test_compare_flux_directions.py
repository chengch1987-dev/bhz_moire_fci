"""Tests for flux-direction comparison reporting."""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "compare_flux_directions.py"
SPEC = importlib.util.spec_from_file_location("compare_flux_directions", SCRIPT_PATH)
compare = importlib.util.module_from_spec(SPEC)
sys.modules["compare_flux_directions"] = compare
assert SPEC.loader is not None
SPEC.loader.exec_module(compare)


FIELDNAMES = [
    "theta_index",
    "theta1",
    "theta2",
    "E0",
    "E1",
    "E2",
    "E3",
    "ground_manifold_width",
    "gap_after_three",
    "gap_ratio",
    "lowest3_sectors",
]


def write_gap_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sample_rows(direction: str) -> list[dict[str, object]]:
    theta1_values = [0.0, 3.14159, 6.28318] if direction == "theta1" else [0.0, 0.0, 0.0]
    theta2_values = [0.0, 0.0, 0.0] if direction == "theta1" else [0.0, 3.14159, 6.28318]
    return [
        {
            "theta_index": 0,
            "theta1": theta1_values[0],
            "theta2": theta2_values[0],
            "E0": -1.0,
            "E1": -0.9,
            "E2": -0.8,
            "E3": -0.5,
            "ground_manifold_width": 0.2,
            "gap_after_three": 0.3,
            "gap_ratio": 1.5,
            "lowest3_sectors": "(0,0);(1,0);(2,0)",
        },
        {
            "theta_index": 1,
            "theta1": theta1_values[1],
            "theta2": theta2_values[1],
            "E0": -1.1,
            "E1": -0.95,
            "E2": -0.84,
            "E3": -0.64,
            "ground_manifold_width": 0.26,
            "gap_after_three": 0.2,
            "gap_ratio": 0.7692307692307693,
            "lowest3_sectors": "(0,1);(1,1);(2,1)",
        },
        {
            "theta_index": 2,
            "theta1": theta1_values[2],
            "theta2": theta2_values[2],
            "E0": -1.0,
            "E1": -0.9,
            "E2": -0.8,
            "E3": -0.499,
            "ground_manifold_width": 0.2,
            "gap_after_three": 0.301,
            "gap_ratio": 1.505,
            "lowest3_sectors": "(0,0);(1,0);(2,0)",
        },
    ]


def test_comparison_reads_csvs_and_computes_required_fields(tmp_path):
    theta1_csv = tmp_path / "theta1.csv"
    theta2_csv = tmp_path / "theta2.csv"
    write_gap_csv(theta1_csv, sample_rows("theta1"))
    write_gap_csv(theta2_csv, sample_rows("theta2"))

    theta1 = compare.diagnostics("theta1", compare.read_gap_rows(theta1_csv))
    theta2 = compare.diagnostics("theta2", compare.read_gap_rows(theta2_csv))

    assert theta1.num_theta == 3
    assert theta1.min_gap_after_three == pytest.approx(0.2)
    assert theta1.max_ground_manifold_width == pytest.approx(0.26)
    assert theta1.min_gap_ratio == pytest.approx(0.7692307692307693)
    assert theta1.endpoint_return_error_lowest4 == pytest.approx(0.001)
    assert theta1.isolated is True
    assert theta2.min_gap_after_three == pytest.approx(0.2)


def test_comparison_script_writes_markdown(tmp_path):
    theta1_csv = tmp_path / "theta1.csv"
    theta2_csv = tmp_path / "theta2.csv"
    output = tmp_path / "comparison.md"
    write_gap_csv(theta1_csv, sample_rows("theta1"))
    write_gap_csv(theta2_csv, sample_rows("theta2"))

    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--theta1-gap-csv",
            str(theta1_csv),
            "--theta2-gap-csv",
            str(theta2_csv),
            "--output",
            str(output),
        ],
        check=True,
        cwd=REPO_ROOT,
    )

    text = output.read_text(encoding="ascii")
    assert "# QWZ Flux Direction Comparison" in text
    assert "theta1 min gap_after_three: 0.20000000000000001" in text
    assert "both directions keep the three-state manifold isolated: True" in text


def test_missing_or_empty_gap_csv_has_clear_error(tmp_path):
    missing = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError, match="missing gap CSV"):
        compare.read_gap_rows(missing)

    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="ascii")
    with pytest.raises(ValueError, match="empty gap CSV"):
        compare.read_gap_rows(empty)
