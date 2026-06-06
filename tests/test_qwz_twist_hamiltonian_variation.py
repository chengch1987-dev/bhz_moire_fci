"""Tests for QWZ twist Hamiltonian variation diagnostics."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_qwz_twist_hamiltonian_variation.py"


def test_twist_hamiltonian_variation_outputs_finite_two_body_values(tmp_path):
    output_dir = tmp_path / "twist_sanity"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--N1",
            "3",
            "--N2",
            "4",
            "--Ne",
            "4",
            "--m",
            "-1.0",
            "--aM",
            "1",
            "--V0",
            "0.0",
            "--band",
            "0",
            "--theta-list",
            "0,0.1",
            "--direction",
            "theta2",
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
    )

    csv_path = output_dir / "theta2_variation.csv"
    assert csv_path.exists()
    with csv_path.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))

    required = {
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
    }
    assert required <= set(rows[0])
    assert len(rows) == 2
    for row in rows:
        assert np.isfinite(float(row["max_abs_delta_two_body"]))
        assert np.isfinite(float(row["rms_delta_two_body"]))
        assert np.isfinite(float(row["relative_rms_delta_two_body"]))
    assert (output_dir / "twist_sanity_report.md").exists()
