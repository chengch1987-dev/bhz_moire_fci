"""Tests for standard-QWZ projected density-operator export."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "export_standard_qwz_projected_density_operators_for_ed.py"
SPEC = importlib.util.spec_from_file_location("export_standard_qwz_projected_density_operators_for_ed", SCRIPT_PATH)
density = importlib.util.module_from_spec(SPEC)
sys.modules["export_standard_qwz_projected_density_operators_for_ed"] = density
assert SPEC.loader is not None
SPEC.loader.exec_module(density)


def uncommented_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def test_standard_qwz_density_exporter_outputs_expected_terms(tmp_path):
    prefix = tmp_path / "standard_qwz"
    result = density.build_density_export(N1=3, N2=4, m=-1.0, band="lower")
    csv_path, summary_path = density.write_density_outputs(prefix, result, metadata={"model": "standard_qwz_projected_density"})

    assert csv_path.exists()
    assert summary_path.exists()
    rows = uncommented_rows(csv_path)
    Norb = 12
    assert len(rows) == Norb * (Norb - 1)
    assert result.summary["terms"] == Norb * (Norb - 1)
    assert abs(float(result.summary["band_chern_fhs_nk31"])) == pytest.approx(1.0)
    assert float(result.summary["lambda_zero_q_error"]) < 1e-10
    assert float(result.summary["form_factor_hermiticity_error"]) < 1e-10
    for row in rows[:100]:
        assert 0 <= int(row["a"]) < Norb
        assert 0 <= int(row["b"]) < Norb
        assert np.isfinite(float(row["re"]))
        assert np.isfinite(float(row["im"]))
