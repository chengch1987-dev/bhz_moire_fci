"""Tests for local QWZ supercell Chern-geometry search."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "local_search_qwz_supercell_chern_geometry.py"
SPEC = importlib.util.spec_from_file_location("local_search_qwz_supercell_chern_geometry", SCRIPT_PATH)
search = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(search)


def test_local_search_region_parsing_works():
    regions = search.default_regions()

    assert [region.name for region in regions] == ["A", "B", "C"]
    assert regions[0].band_min == 40
    assert regions[0].band_max == 95


def test_band_windows_are_respected():
    region = search.SearchRegion("test", [-1.0], [2], [0.1], 3, 20)

    assert search.band_window(region, dimension=8) == (3, 7)


def test_isolated_chern_filtering_and_top20_retention():
    rows = [
        {"flatness": 3.0},
        {"flatness": 1.5},
        {"flatness": 0.1},
    ]
    retained = search.retain_screened_candidates(rows)

    assert rows[0] in retained
    assert rows[1] in retained


def test_scoring_functions_penalize_large_relomega():
    low = search.validation.scores(flatness=5.0, rel_omega=0.2, mean_t_norm=0.2)
    high = search.validation.scores(flatness=5.0, rel_omega=2.0, mean_t_norm=0.2)

    assert low["score_strict"] > high["score_strict"]
    assert low["score_geometry_first"] > high["score_geometry_first"]


def test_output_csv_has_required_columns(tmp_path):
    row = {
        column: 0.0
        for column in search.CSV_COLUMNS
        if column not in ("region", "tag", "geometry_evaluated")
    }
    row.update({"region": "test", "tag": "candidate", "geometry_evaluated": True})
    csv_path = tmp_path / "rows.csv"
    search.write_csv(csv_path, [row])

    with csv_path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        assert set(search.CSV_COLUMNS).issubset(reader.fieldnames)
