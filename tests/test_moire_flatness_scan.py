"""Tests for the moire BHZ flatness scan script."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import h5py
import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "scan_moire_bhz_flatness.py"
SPEC = importlib.util.spec_from_file_location("scan_moire_bhz_flatness", SCRIPT_PATH)
scan = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(scan)


def test_quick_scan_rows_outputs_and_metric_consistency(tmp_path):
    rows, points = scan.scan_parameter_grid(
        m_values=[-1.0],
        a_m_values=[8.0],
        v0_values=[0.2],
        cutoff=1,
        nk=5,
        max_bands=4,
        progress=False,
    )

    modes = {row["mode"] for row in rows}
    assert modes == {"spin_up", "full_pair"}
    assert len(rows) == 8
    assert points[0]["max_pair_splitting"] < 1e-12
    assert points[0]["metric_disagreement"] < 1e-10

    for spin_row in [row for row in rows if row["mode"] == "spin_up"]:
        pair_row = next(
            row
            for row in rows
            if row["mode"] == "full_pair" and row["index"] == spin_row["index"]
        )
        np.testing.assert_allclose(spin_row["bandwidth"], pair_row["bandwidth"], atol=1e-10)
        np.testing.assert_allclose(spin_row["gap"], pair_row["gap"], atol=1e-10)
        np.testing.assert_allclose(spin_row["flatness"], pair_row["flatness"], atol=1e-10)

    paths = scan.output_paths("scan_test", root=tmp_path)
    config = {
        "m_values": [-1.0],
        "a_m_values": [8.0],
        "v0_values": [0.2],
        "cutoff": 1,
        "nk": 5,
        "max_bands": 4,
        "output_prefix": "scan_test",
    }
    scan.write_csv(paths["csv"], rows)
    scan.write_hdf5(paths["h5"], rows, points, config)

    with paths["csv"].open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        assert set(scan.CSV_COLUMNS).issubset(reader.fieldnames)
        csv_rows = list(reader)
    assert len(csv_rows) == len(rows)
    assert any(row["isolated"] in {"True", "False"} for row in csv_rows)

    with h5py.File(paths["h5"], "r") as handle:
        assert handle.attrs["model"] == "square moire BHZ flatness scan"
        assert handle.attrs["cutoff"] == 1
        assert handle.attrs["Nk"] == 5
        assert handle.attrs["max_bands"] == 4
        np.testing.assert_allclose(handle.attrs["m_values"], [-1.0])
        assert "rows/mode" in handle
        assert "points/max_pair_splitting" in handle
