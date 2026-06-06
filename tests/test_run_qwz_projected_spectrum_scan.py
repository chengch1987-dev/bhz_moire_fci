"""Tests for the projected-QWZ sparse spectrum scan driver."""

from __future__ import annotations

import csv
import importlib.util
import sys
from argparse import Namespace
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_qwz_projected_spectrum_scan.py"
SPEC = importlib.util.spec_from_file_location("run_qwz_projected_spectrum_scan", SCRIPT_PATH)
scan = importlib.util.module_from_spec(SPEC)
sys.modules["run_qwz_projected_spectrum_scan"] = scan
assert SPEC.loader is not None
SPEC.loader.exec_module(scan)


def test_build_run_specs_handles_constant_alpha_na(tmp_path):
    args = Namespace(
        systems="3x3:3",
        interactions="constant",
        alphas="0,1",
        strengths="1.0",
        band_mode="flat",
        output_dir=tmp_path,
    )
    specs = scan.build_run_specs(args)
    assert len(specs) == 1
    assert specs[0].interaction == "constant"
    assert specs[0].alpha is None


def test_minimal_scan_creates_summary_and_report(tmp_path):
    runner = Path("ed_cpp/build/run_spectrum")
    if not runner.exists():
        runner = Path("ed_cpp/build/run_dense_spectrum")
    assert runner.exists()

    args = Namespace(
        systems="3x3:3",
        alphas="0",
        strengths="1.0",
        band_mode="flat",
        interactions="constant",
        num_eigs_per_sector=4,
        ncv=12,
        max_iter=1000,
        tol=1e-9,
        output_dir=tmp_path,
        runner=runner,
        exporter=Path("scripts/export_qwz_projected_interaction_for_ed.py"),
        plotter=Path("scripts/plot_ed_spectrum_summary.py"),
        dry_run=False,
    )

    specs = scan.build_run_specs(args)
    rows = []
    for spec in specs:
        scan.run_checked(scan.export_command(args, spec))
        scan.run_checked(scan.spectrum_command(args, spec))
        rows.append(scan.row_from_summary(spec, scan.spectrum_summary_path(scan.spectrum_csv_path(args.output_dir, spec))))

    summary_path = tmp_path / "scan_summary.csv"
    report_path = tmp_path / "scan_report.md"
    scan.write_scan_summary(summary_path, rows)
    scan.write_report(report_path, rows)

    assert summary_path.exists()
    assert report_path.exists()
    with summary_path.open(newline="", encoding="ascii") as handle:
        parsed = list(csv.DictReader(handle))
    assert parsed
    required = {"N1", "N2", "Ne", "interaction", "alpha", "band_mode", "gap_ratio", "failed_sectors"}
    assert required.issubset(parsed[0].keys())
    if int(parsed[0]["failed_sectors"]) == 0:
        assert parsed[0]["gap_ratio"] not in {"", "nan"}
    assert "not an FCI claim" in report_path.read_text(encoding="ascii")
