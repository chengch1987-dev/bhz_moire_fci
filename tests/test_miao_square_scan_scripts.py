"""Lightweight tests for Miao square Cd3As2 scan scripts."""

from __future__ import annotations

import csv
import subprocess
import sys

import numpy as np

from bhzmoire.continuum_geometry import boundary_geometry_diagnostics
from bhzmoire.continuum_scan_utils import near_gap_band_indices


def test_near_gap_band_indices_for_requested_window():
    assert near_gap_band_indices(1) == [5, 6, 7, 8, 9, 10, 11, 12]
    assert near_gap_band_indices(2) == [21, 22, 23, 24, 25, 26, 27, 28]
    assert near_gap_band_indices(3) == [45, 46, 47, 48, 49, 50, 51, 52]


def test_boundary_geometry_diagnostic_logic():
    metric = np.ones((4, 4), dtype=float)
    ideal = np.ones((4, 4), dtype=float)
    metric[-1, 1] = 10.0
    ideal[1, 1] = 8.0
    diagnostics = boundary_geometry_diagnostics(metric, ideal)

    assert diagnostics["max_metric_trace"] == 10.0
    assert diagnostics["boundary_max_metric_trace"] == 10.0
    assert diagnostics["interior_max_metric_trace"] == 1.0
    assert diagnostics["max_metric_trace_on_boundary"]
    assert diagnostics["max_ideal_violation"] == 8.0
    assert diagnostics["boundary_max_ideal_violation"] == 1.0
    assert diagnostics["interior_max_ideal_violation"] == 8.0
    assert not diagnostics["max_ideal_violation_on_boundary"]


def test_miao_single_point_dry_run_writes_csv_and_report(tmp_path):
    csv_path = tmp_path / "single.csv"
    report_path = tmp_path / "single.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/run_miao_square_cd3as2_single_point.py",
            "--dry-run",
            "--csv",
            str(csv_path),
            "--report",
            str(report_path),
        ],
        check=True,
    )

    assert report_path.exists()
    with csv_path.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["preset"] == "cd3as2_miao_square_delta_m5"
    assert rows[0]["band"] == "48"


def test_miao_scan_dry_run_writes_csv_and_report(tmp_path):
    csv_path = tmp_path / "scan.csv"
    report_path = tmp_path / "scan.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/scan_miao_square_cd3as2_parameter_grid.py",
            "--dry-run",
            "--output",
            str(csv_path),
            "--report",
            str(report_path),
        ],
        check=True,
    )

    assert report_path.exists()
    with csv_path.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert {"delta_meV", "V0_meV", "chern", "direct_gap_meV", "flatness_direct_gap_over_W"}.issubset(
        rows[0]
    )


def test_miao_convergence_dry_run_writes_csv_and_report(tmp_path):
    csv_path = tmp_path / "conv.csv"
    report_path = tmp_path / "conv.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/check_miao_square_cd3as2_convergence.py",
            "--dry-run",
            "--output",
            str(csv_path),
            "--report",
            str(report_path),
        ],
        check=True,
    )

    assert report_path.exists()
    with csv_path.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["band_selector"] == "top_valence"


def test_miao_near_gap_scan_dry_run_writes_csv_and_report(tmp_path):
    csv_path = tmp_path / "near_gap.csv"
    report_path = tmp_path / "near_gap.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/scan_miao_square_cd3as2_near_gap_bands.py",
            "--dry-run",
            "--output",
            str(csv_path),
            "--report",
            str(report_path),
        ],
        check=True,
    )

    assert report_path.exists()
    with csv_path.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["band"] == "45"
    assert "max_metric_trace_on_boundary" in rows[0]


def test_miao_refinement_dry_run_writes_csv_and_report(tmp_path):
    csv_path = tmp_path / "refined.csv"
    report_path = tmp_path / "refined.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/refine_miao_square_cd3as2_candidates.py",
            "--dry-run",
            "--output",
            str(csv_path),
            "--report",
            str(report_path),
        ],
        check=True,
    )

    assert report_path.exists()
    with csv_path.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["Gcut"] == "4"
