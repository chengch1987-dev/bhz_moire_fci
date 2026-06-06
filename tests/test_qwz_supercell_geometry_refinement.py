"""Tests for refined QWZ supercell geometry search scoring."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "refine_qwz_supercell_geometry_search.py"
SPEC = importlib.util.spec_from_file_location("refine_qwz_supercell_geometry_search", SCRIPT_PATH)
refine = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(refine)


def test_geometry_score_uses_requested_denominator():
    row = {"berry_relative_std": 0.5, "mean_T_over_abs_mean_omega": 1.5}

    np.testing.assert_allclose(refine.geometry_score(row), 1.0 / 3.0)


def test_combined_score_is_flatness_times_geometry_score():
    row = {"flatness": 2.4, "berry_relative_std": 0.2, "mean_T_over_abs_mean_omega": 0.8}

    np.testing.assert_allclose(refine.combined_score(row), 1.2)


def test_unique_candidate_filter_keeps_isolated_chern_bands():
    rows = [
        {"m": -1.0, "aM": 8, "V0": 0.8, "band": 22, "candidate": True, "flatness": 1.0},
        {"m": -1.0, "aM": 8, "V0": 0.8, "band": 22, "candidate": True, "flatness": 2.0},
        {"m": -1.0, "aM": 8, "V0": 0.8, "band": 23, "candidate": False, "flatness": 3.0},
    ]

    candidates = refine.unique_isolated_chern_candidates(rows)

    assert len(candidates) == 1
    assert candidates[0]["flatness"] == 2.0


def test_preselect_geometry_candidates_keeps_top_flatness_rows():
    rows = [{"flatness": value} for value in [0.5, 2.0, 1.0]]

    selected = refine.preselect_geometry_candidates(rows, 2)

    assert [row["flatness"] for row in selected] == [2.0, 1.0]
