"""Tests for Tan Cd3As2 triangular continuum scan scripts."""

from __future__ import annotations

import csv
import subprocess
import sys

import numpy as np

from bhzmoire.continuum_params import get_continuum_bhz_preset
from bhzmoire.continuum_plane_wave import plane_wave_hamiltonian


def test_tan_triangular_preset_values():
    preset = get_continuum_bhz_preset("cd3as2_tan_valence_8nm_triangular")
    assert not preset.is_placeholder
    assert preset.params.A == 88.9
    assert preset.params.B == -135.0
    assert preset.params.D == -115.0
    assert preset.params.M == 8.45
    assert preset.params.C == 0.0
    assert preset.recommended["aM_nm"] == 20.0
    assert preset.recommended["V0_meV"] == 10.0


def test_triangular_tan_hamiltonian_is_hermitian_for_zero_phase():
    params = get_continuum_bhz_preset("cd3as2_tan_valence_8nm_triangular").params
    ham = plane_wave_hamiltonian(
        0.01,
        -0.02,
        params,
        LM=20.0,
        Gcut=1,
        V0=10.0,
        lattice_type="triangular",
        potential_type="triangular_one_shell",
        phi=0.0,
    )
    np.testing.assert_allclose(ham, ham.conj().T, atol=1e-14)


def test_triangular_tan_hamiltonian_is_hermitian_for_nonzero_phase():
    params = get_continuum_bhz_preset("cd3as2_tan_valence_8nm_triangular").params
    ham = plane_wave_hamiltonian(
        0.01,
        -0.02,
        params,
        LM=20.0,
        Gcut=1,
        V0=10.0,
        lattice_type="triangular",
        potential_type="triangular_one_shell",
        phi=0.37,
    )
    np.testing.assert_allclose(ham, ham.conj().T, atol=1e-14)


def test_tan_single_point_dry_run_writes_csv_and_report(tmp_path):
    csv_path = tmp_path / "single.csv"
    report_path = tmp_path / "single.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/run_tan_cd3as2_triangular_single_point.py",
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
    assert rows[0]["preset"] == "cd3as2_tan_valence_8nm_triangular"
    assert rows[0]["band"] == "80"


def test_tan_near_gap_scan_dry_run_writes_csv_and_report(tmp_path):
    csv_path = tmp_path / "scan.csv"
    report_path = tmp_path / "scan.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/scan_tan_cd3as2_triangular_near_gap_bands.py",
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
    assert rows[0]["band"] == "77"


def test_tan_refinement_dry_run_writes_csv_and_report(tmp_path):
    csv_path = tmp_path / "refined.csv"
    report_path = tmp_path / "refined.md"
    subprocess.run(
        [
            sys.executable,
            "scripts/refine_tan_cd3as2_triangular_candidates.py",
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
    assert rows[0]["Gcut"] == "5"
