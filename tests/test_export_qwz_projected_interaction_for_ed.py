"""Tests for projected QWZ one-band interaction export for ED."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "export_qwz_projected_interaction_for_ed.py"
SPEC = importlib.util.spec_from_file_location("export_qwz_projected_interaction_for_ed", SCRIPT_PATH)
exporter = importlib.util.module_from_spec(SPEC)
sys.modules["export_qwz_projected_interaction_for_ed"] = exporter
assert SPEC.loader is not None
SPEC.loader.exec_module(exporter)


def uncommented_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        payload = (line for line in handle if not line.startswith("#"))
        return list(csv.DictReader(payload))


def test_projected_interaction_exporter_outputs_valid_terms(tmp_path):
    prefix = tmp_path / "qwz_projected_test"
    result = exporter.build_export(N1=3, N2=4, Ne=4)
    one_body_path, two_body_path, summary_path = exporter.write_outputs(
        prefix,
        result,
        metadata={
            "model": "qwz_projected_oneband",
            "N1": 3,
            "N2": 4,
            "Ne": 4,
            "index_convention": "idx=k1+N1*k2",
        },
    )

    assert one_body_path.exists()
    assert two_body_path.exists()
    assert summary_path.exists()

    one_body = uncommented_rows(one_body_path)
    two_body = uncommented_rows(two_body_path)
    assert one_body[0].keys() == {"a", "b", "re", "im"}
    assert two_body[0].keys() == {"a", "b", "c", "d", "re", "im"}
    assert len(one_body) == 12
    assert len(two_body) > 0

    Norb = 12
    for row in one_body:
        assert 0 <= int(row["a"]) < Norb
        assert 0 <= int(row["b"]) < Norb
        assert np.isfinite(float(row["re"]))
        assert np.isfinite(float(row["im"]))

    for row in two_body:
        for key in ("a", "b", "c", "d"):
            assert 0 <= int(row[key]) < Norb
        assert np.isfinite(float(row["re"]))
        assert np.isfinite(float(row["im"]))

    assert np.max(np.abs(result.form_factors[:, :, 0, 0] - 1.0)) < 1e-10
    assert float(result.summary["form_factor_hermiticity_error"]) < 1e-10

    summary = summary_path.read_text(encoding="ascii")
    for key in (
        "bandwidth",
        "lambda_abs_min",
        "lambda_abs_max",
        "lambda_abs_mean",
        "form_factor_hermiticity_error",
        "one_body_terms",
        "two_body_terms",
        "dropped_terms",
        "q0_removed",
    ):
        assert f"{key}=" in summary


def test_flatten_band_export_has_no_one_body_terms():
    result = exporter.build_export(N1=2, N2=2, Ne=2, m=-1.0, aM=1, V0=0.0, band=0, include_dispersion=False)
    assert result.one_body_terms == []
    assert result.summary["flatten_band"] is True
    assert result.summary["two_body_terms"] > 0


def test_zero_twist_matches_default_export():
    default = exporter.build_export(N1=2, N2=2, Ne=2, m=-1.0, aM=1, V0=0.0, band=0)
    twisted_zero = exporter.build_export(N1=2, N2=2, Ne=2, m=-1.0, aM=1, V0=0.0, band=0, theta1=0.0, theta2=0.0)

    assert np.allclose(default.energies, twisted_zero.energies)
    assert np.allclose(default.form_factors, twisted_zero.form_factors)
    assert default.one_body_terms == twisted_zero.one_body_terms
    assert default.two_body_terms == twisted_zero.two_body_terms
