"""Tests for the moire BHZ candidate refinement script."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import h5py
import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "refine_moire_bhz_candidates.py"
SPEC = importlib.util.spec_from_file_location("refine_moire_bhz_candidates", SCRIPT_PATH)
refine = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(refine)


def test_tiny_candidate_refinement_outputs_and_consistency(tmp_path):
    candidates = [{"m": -1.0, "aM": 8.0, "V0": 0.2, "band": 2}]
    rows = refine.refine_candidates(candidates, nk_values=[5], cutoff_values=[1], progress=False)

    assert len(rows) == 1
    row = rows[0]
    assert row["bandwidth"] > 0.0
    assert np.isfinite(row["bandwidth"])
    assert np.isfinite(row["gap"])
    assert np.isfinite(row["flatness"])
    assert row["max_pair_splitting"] < 1e-12
    assert row["metric_disagreement"] < 1e-10
    np.testing.assert_allclose(row["bandwidth"], row["pair_bandwidth"], atol=1e-10)
    np.testing.assert_allclose(row["gap"], row["pair_gap"], atol=1e-10)
    np.testing.assert_allclose(row["flatness"], row["pair_flatness"], atol=1e-10)

    paths = refine.output_paths("refine_test", root=tmp_path)
    refine.write_csv(paths["csv"], rows)
    refine.write_hdf5(paths["h5"], rows, candidates, nk_values=[5], cutoff_values=[1])

    with paths["csv"].open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        assert set(refine.CSV_COLUMNS).issubset(reader.fieldnames)
        csv_rows = list(reader)
    assert len(csv_rows) == 1

    with h5py.File(paths["h5"], "r") as handle:
        assert handle.attrs["model"] == "square moire BHZ candidate refinement"
        np.testing.assert_array_equal(handle.attrs["nk_values"], [5])
        np.testing.assert_array_equal(handle.attrs["cutoff_values"], [1])
        assert "candidates/m" in handle
        assert "rows/bandwidth" in handle
        np.testing.assert_allclose(handle["rows/metric_disagreement"][()], [row["metric_disagreement"]])
