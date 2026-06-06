"""Tests for projected QWZ density-operator export for ED."""

from __future__ import annotations

import csv
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
SCRIPT_PATH = SCRIPT_DIR / "export_qwz_projected_density_operators_for_ed.py"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
SPEC = importlib.util.spec_from_file_location("export_qwz_projected_density_operators_for_ed", SCRIPT_PATH)
exporter = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules["export_qwz_projected_density_operators_for_ed"] = exporter
SPEC.loader.exec_module(exporter)


def read_data_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(row for row in handle if not row.startswith("#")))


def test_projected_density_exporter_outputs_valid_terms(tmp_path: Path) -> None:
    N1, N2 = 3, 4
    prefix = tmp_path / "qwz_density_test"

    result = exporter.build_density_export(N1=N1, N2=N2)
    density_path, summary_path = exporter.write_density_outputs(
        prefix,
        result,
        metadata={
            "model": "qwz_projected_density",
            "N1": N1,
            "N2": N2,
            "index_convention": "index=k1+N1*k2",
        },
    )

    assert density_path.exists()
    assert summary_path.exists()

    rows = read_data_rows(density_path)
    Norb = N1 * N2
    assert len({(int(row["q1"]), int(row["q2"])) for row in rows}) == Norb - 1
    assert len(rows) == Norb * (Norb - 1)

    for row in rows:
        assert 0 <= int(row["a"]) < Norb
        assert 0 <= int(row["b"]) < Norb
        assert math.isfinite(float(row["re"]))
        assert math.isfinite(float(row["im"]))

    assert result.summary["q_vectors"] == Norb - 1
    assert result.summary["terms"] == Norb * (Norb - 1)
    assert float(result.summary["lambda_zero_q_error"]) < 1e-10
    assert float(result.summary["form_factor_hermiticity_error"]) < 1e-10
    assert np.isfinite(float(result.summary["lambda_abs_mean"]))
