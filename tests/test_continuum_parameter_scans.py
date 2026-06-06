"""Tests for continuum BHZ parameter presets and lightweight scan scripts."""

from __future__ import annotations

import csv
import subprocess
import sys

from bhzmoire.continuum_params import get_continuum_bhz_preset, list_continuum_bhz_presets


def test_placeholder_preset_loading_works():
    names = list_continuum_bhz_presets()
    assert "placeholder_validation" in names
    preset = get_continuum_bhz_preset("placeholder_validation")
    assert preset.is_placeholder
    assert preset.params.A == 365.0
    assert preset.params.M == -10.0


def test_parameter_grid_script_tiny_mode_writes_csv(tmp_path):
    output = tmp_path / "parameter_grid.csv"
    subprocess.run(
        [
            sys.executable,
            "scripts/scan_continuum_bhz_parameter_grid.py",
            "--tiny",
            "--output",
            str(output),
        ],
        check=True,
    )

    with output.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert {"preset", "LM_nm", "V0_meV", "Gcut", "Nk", "band", "chern", "bandwidth_W_meV"}.issubset(
        rows[0].keys()
    )


def test_convergence_script_tiny_mode_writes_csv(tmp_path):
    output = tmp_path / "convergence.csv"
    subprocess.run(
        [
            sys.executable,
            "scripts/check_continuum_bhz_convergence.py",
            "--tiny",
            "--output",
            str(output),
        ],
        check=True,
    )

    with output.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    assert rows
    assert {"preset", "LM_nm", "V0_meV", "band", "Gcut", "Nk", "chern", "direct_gap_meV"}.issubset(
        rows[0].keys()
    )
