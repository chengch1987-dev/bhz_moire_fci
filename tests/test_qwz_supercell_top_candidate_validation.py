"""Tests for top QWZ supercell candidate validation."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "validate_qwz_supercell_top_candidates.py"
SPEC = importlib.util.spec_from_file_location("validate_qwz_supercell_top_candidates", SCRIPT_PATH)
validate = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(validate)


def test_validation_rows_are_produced_for_tiny_candidate():
    rows, _ = validate.run_validation([{"m": -1.0, "aM": 1, "V0": 0.0, "band": 0}], [5])

    assert len(rows) == 1
    assert rows[0]["tag"] == "mm1_aM1_V00_band0"


def test_required_csv_columns_exist(tmp_path):
    rows, _ = validate.run_validation([{"m": -1.0, "aM": 1, "V0": 0.0, "band": 0}], [5])
    csv_path = tmp_path / "validation.csv"
    validate.write_csv(csv_path, rows)

    with csv_path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        assert set(validate.CSV_COLUMNS).issubset(reader.fieldnames)


def test_scores_are_finite_when_bandwidth_is_positive():
    values = validate.scores(flatness=2.0, rel_omega=0.5, mean_t_norm=0.25)

    assert all(np.isfinite(value) for value in values.values())
    assert values["score_old"] > values["score_strict"] > values["score_geometry_first"]


def test_chern_numbers_are_integer_for_isolated_tiny_band():
    rows, _ = validate.run_validation([{"m": -1.0, "aM": 1, "V0": 0.0, "band": 0}], [7])
    row = rows[0]

    assert row["gap"] > 0.0
    np.testing.assert_allclose(row["chern"], row["chern_rounded"], atol=1e-12)


def test_candidate_card_generation_works_for_tiny_example(tmp_path):
    rows, card_data = validate.run_validation([{"m": -1.0, "aM": 1, "V0": 0.0, "band": 0}], [5])
    tag = rows[0]["tag"]

    paths = validate.make_candidate_card(tmp_path, tag, card_data[tag])

    assert len(paths) == 2
    assert all(path.exists() for path in paths)
