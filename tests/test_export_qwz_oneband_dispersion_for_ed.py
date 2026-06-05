"""Tests for QWZ one-band dispersion export for C++ ED."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "export_qwz_oneband_dispersion_for_ed.py"
SPEC = importlib.util.spec_from_file_location("export_qwz_oneband_dispersion_for_ed", SCRIPT_PATH)
exporter = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(exporter)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        payload = (line for line in handle if not line.startswith("#"))
        return list(csv.DictReader(payload))


def test_exporter_writes_reproducible_finite_grid(tmp_path):
    path_a = tmp_path / "dispersion_a.csv"
    path_b = tmp_path / "dispersion_b.csv"
    kwargs = {"N1": 3, "N2": 4, "Ne": 4, "m": -1.3, "aM": 8, "V0": 0.85, "band": 83}

    rows = exporter.dispersion_rows(
        N1=kwargs["N1"],
        N2=kwargs["N2"],
        m=kwargs["m"],
        aM=kwargs["aM"],
        V0=kwargs["V0"],
        band=kwargs["band"],
    )
    exporter.write_csv(path_a, rows, **kwargs)
    exporter.write_csv(path_b, rows, **kwargs)

    assert path_a.exists()
    assert path_a.read_bytes() == path_b.read_bytes()

    parsed = read_rows(path_a)
    assert len(parsed) == kwargs["N1"] * kwargs["N2"]
    energies = np.array([float(row["energy"]) for row in parsed])
    assert np.all(np.isfinite(energies))
    bandwidth = float(np.max(energies) - np.min(energies))
    assert 0.0 < bandwidth < 0.2

    for row in parsed:
        index = int(row["index"])
        k1 = int(row["k1"])
        k2 = int(row["k2"])
        assert index == k1 + kwargs["N1"] * k2


def test_tiny_exporter_grid_has_correct_indices_and_nonzero_bandwidth(tmp_path):
    path = tmp_path / "tiny.csv"
    kwargs = {"N1": 2, "N2": 3, "Ne": 2, "m": -1.0, "aM": 1, "V0": 0.0, "band": 0}
    rows = exporter.dispersion_rows(
        N1=kwargs["N1"],
        N2=kwargs["N2"],
        m=kwargs["m"],
        aM=kwargs["aM"],
        V0=kwargs["V0"],
        band=kwargs["band"],
    )
    exporter.write_csv(path, rows, **kwargs)

    parsed = read_rows(path)
    assert len(parsed) == kwargs["N1"] * kwargs["N2"]
    assert [int(row["index"]) for row in parsed] == list(range(kwargs["N1"] * kwargs["N2"]))
    assert np.ptp([float(row["energy"]) for row in parsed]) > 0.0
