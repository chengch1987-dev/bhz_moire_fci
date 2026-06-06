"""Tests for exact QWZ supercell sanity scans."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import h5py
import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "scan_qwz_supercell_sanity.py"
SPEC = importlib.util.spec_from_file_location("scan_qwz_supercell_sanity", SCRIPT_PATH)
scan = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(scan)


def test_v0_zero_folded_bands_are_finite_and_dispersive_unless_accidental():
    rows = scan.compute_scan_point(
        "test_v0_zero",
        mass=-1.0,
        a_m=6,
        v0=0.0,
        bands=[0, 1, 2, 3],
        nk=5,
    )

    bandwidths = np.array([row["bandwidth"] for row in rows], dtype=float)
    assert np.all(np.isfinite(bandwidths))
    assert np.any(bandwidths > 1e-10)


def test_exact_sanity_scan_metrics_are_finite_when_bandwidth_is_positive(tmp_path):
    scan_specs = scan.default_scan_specs(v0_values=[0.0, 0.4], a_m_values=[4, 6])
    rows = scan.run_scan(scan_specs, bands=[0, 1], nk=5, progress=False)

    assert len(rows) == 12
    for row in rows:
        assert np.isfinite(row["bandwidth"])
        assert np.isfinite(row["gap"])
        if row["bandwidth"] > 0.0:
            assert np.isfinite(row["flatness"])

    paths = scan.output_paths("qwz_scan_test", root=tmp_path)
    scan.write_csv(paths["csv"], rows)
    scan.write_hdf5(paths["h5"], rows, scan_specs, bands=[0, 1], nk=5)
    trends = scan.write_summary(paths["summary"], rows)

    with paths["csv"].open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        assert set(scan.CSV_COLUMNS).issubset(reader.fieldnames)
        csv_rows = list(reader)
    assert len(csv_rows) == len(rows)

    with h5py.File(paths["h5"], "r") as handle:
        assert handle.attrs["model"] == "exact spin-up QWZ supercell sanity scan"
        assert handle.attrs["Nk"] == 5
        np.testing.assert_array_equal(handle.attrs["bands"], [0, 1])
        assert "rows/bandwidth" in handle
        assert "scan_specs/scan" in handle

    assert paths["summary"].exists()
    assert isinstance(trends["v0_zero_dispersive"], bool)
