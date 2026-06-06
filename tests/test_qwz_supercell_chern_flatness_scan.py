"""Tests for exact-supercell QWZ Chern-flatness scans."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "scan_qwz_supercell_chern_flatness.py"
SPEC = importlib.util.spec_from_file_location("scan_qwz_supercell_chern_flatness", SCRIPT_PATH)
scan = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(scan)


def test_quick_scan_produces_rows():
    rows, _ = scan.scan_all([-1.0], [6], [0.4], nk=9, max_bands=12, progress=False)

    assert len(rows) == 12
    assert {row["tag"] for row in rows} == {"mm1_aM6_V00p4"}


def test_required_csv_columns_exist(tmp_path):
    rows, _ = scan.scan_all([-1.0], [6], [0.4], nk=9, max_bands=4, progress=False)
    csv_path = tmp_path / "scan.csv"
    scan.write_csv(csv_path, rows)

    with csv_path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        assert set(scan.CSV_COLUMNS).issubset(reader.fieldnames)


def test_chern_numbers_are_finite_and_integer_for_isolated_bands():
    rows, _ = scan.scan_all([-1.0], [6], [0.4], nk=9, max_bands=12, progress=False)
    isolated = [row for row in rows if row["isolated"]]

    assert isolated
    assert all(np.isfinite(float(row["chern"])) for row in isolated)
    for row in isolated:
        np.testing.assert_allclose(float(row["chern"]), int(row["chern_rounded"]), atol=1e-8)


def test_sewn_and_no_sewing_outputs_are_recorded():
    rows, _ = scan.scan_all([-1.0], [6], [0.4], nk=9, max_bands=4, progress=False)

    assert all("chern" in row for row in rows)
    assert all("chern_no_sewing" in row for row in rows)
    assert all(np.isfinite(float(row["chern_no_sewing"])) for row in rows)


def test_isolated_chern_candidate_filtering_on_synthetic_rows():
    rows = [
        {"isolated": True, "chern_integer": True, "chern_rounded": 1},
        {"isolated": True, "chern_integer": True, "chern_rounded": -1},
        {"isolated": True, "chern_integer": True, "chern_rounded": 0},
        {"isolated": False, "chern_integer": True, "chern_rounded": 1},
        {"isolated": True, "chern_integer": False, "chern_rounded": 1},
    ]

    candidates = scan.isolated_chern_candidates(rows)

    assert len(candidates) == 2
    assert {row["chern_rounded"] for row in candidates} == {1, -1}
