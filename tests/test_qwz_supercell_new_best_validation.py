"""Tests for new-best QWZ supercell validation helpers."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "validate_qwz_supercell_new_best.py"
SPEC = importlib.util.spec_from_file_location("validate_qwz_supercell_new_best", SCRIPT_PATH)
validate = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(validate)


def test_output_columns_are_available_from_validation_module(tmp_path):
    rows, _ = validate.validation.run_validation([{"m": -1.0, "aM": 1, "V0": 0.0, "band": 0}], [5])
    csv_path = tmp_path / "rows.csv"
    validate.validation.write_csv(csv_path, rows)

    with csv_path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        assert set(validate.validation.CSV_COLUMNS).issubset(reader.fieldnames)


def test_grid_relation_detects_sign_reversal():
    grid = np.arange(9, dtype=float).reshape(3, 3)
    relation = validate.best_grid_relation(grid, -grid)

    assert relation["sign"] == -1
    assert relation["relative_error"] < 1e-14


def test_band_comparison_helper_works_for_tiny_pair():
    candidates = [
        {"m": -1.0, "aM": 1, "V0": 0.0, "band": 0},
        {"m": -1.0, "aM": 1, "V0": 0.0, "band": 1},
    ]
    _, card_data = validate.validation.run_validation(candidates, [5])
    comparison = validate.band_pair_comparison(card_data, mass=-1.0, a_m=1, v0=0.0, band_a=0, band_b=1)

    assert comparison["both_isolated"]
    assert comparison["chern_a"] == -comparison["chern_b"]


def test_scores_are_finite_for_tiny_validation_row():
    rows, _ = validate.validation.run_validation([{"m": -1.0, "aM": 1, "V0": 0.0, "band": 0}], [5])
    row = rows[0]

    assert np.isfinite(row["score_strict"])
    assert np.isfinite(row["score_geometry_first"])
    np.testing.assert_allclose(row["chern"], row["chern_rounded"], atol=1e-12)
