"""Tests for standard-QWZ projected interaction export for ED."""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "export_standard_qwz_projected_interaction_for_ed.py"
SPEC = importlib.util.spec_from_file_location("export_standard_qwz_projected_interaction_for_ed", SCRIPT_PATH)
exporter = importlib.util.module_from_spec(SPEC)
sys.modules["export_standard_qwz_projected_interaction_for_ed"] = exporter
assert SPEC.loader is not None
SPEC.loader.exec_module(exporter)


def uncommented_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def test_standard_qwz_exporter_outputs_valid_terms(tmp_path):
    prefix = tmp_path / "standard_qwz"
    result = exporter.build_export(N1=3, N2=4, Ne=4, m=-1.0, band="lower", q_length_scale=8.0, include_dispersion=True)
    one_body, two_body, summary = exporter.write_outputs(
        prefix,
        result,
        metadata={"model": "standard_qwz_projected_oneband", "N1": 3, "N2": 4, "Ne": 4},
    )

    assert one_body.exists()
    assert two_body.exists()
    assert summary.exists()
    assert len(uncommented_rows(one_body)) == 12
    assert len(uncommented_rows(two_body)) > 0
    assert abs(float(result.summary["band_chern_fhs_nk31"])) == pytest.approx(1.0)
    assert float(result.summary["lambda_zero_q_error"]) < 1e-10
    assert float(result.summary["form_factor_hermiticity_error"]) < 1e-10

    for row in uncommented_rows(two_body)[:100]:
        assert np.isfinite(float(row["re"]))
        assert np.isfinite(float(row["im"]))
    text = summary.read_text(encoding="ascii")
    assert "band_chern_fhs_nk31=" in text
    assert "q_length_scale=" in text


def test_flat_standard_qwz_export_has_no_one_body_terms():
    result = exporter.build_export(N1=3, N2=4, Ne=4, m=-1.0, band="lower", include_dispersion=False)
    assert result.one_body_terms == []
    assert result.summary["flatten_band"] is True


def test_standard_qwz_cpp_import_hermiticity_if_runner_exists(tmp_path):
    runner = REPO_ROOT / "ed_cpp" / "build" / "run_spectrum"
    if not runner.exists():
        runner = REPO_ROOT / "ed_cpp" / "build" / "run_dense_spectrum"
    if not runner.exists():
        return
    prefix = tmp_path / "standard_qwz"
    result = exporter.build_export(N1=3, N2=4, Ne=4, m=-1.0, band="lower", include_dispersion=False)
    one_body, two_body, _summary = exporter.write_outputs(prefix, result, metadata={})
    output = tmp_path / "spectrum.csv"
    subprocess.run(
        [
            str(runner),
            "--solver",
            "sparse",
            "--N1",
            "3",
            "--N2",
            "4",
            "--Ne",
            "4",
            "--one-body",
            str(one_body),
            "--two-body",
            str(two_body),
            "--output",
            str(output),
            "--num-eigs-per-sector",
            "2",
            "--ncv",
            "12",
            "--max-iter",
            "1000",
            "--tol",
            "1e-10",
        ],
        check=True,
    )
    summary = output.with_name(output.stem + "_summary.txt").read_text(encoding="ascii")
    values = dict(line.split("=", 1) for line in summary.splitlines() if "=" in line)
    assert float(values["max_hermiticity_error"]) < 1e-10
