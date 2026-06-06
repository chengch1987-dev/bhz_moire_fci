"""Tests for QWZ twist orbital-overlap export."""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "export_qwz_twist_orbital_overlaps_for_ed.py"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="ascii") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def test_twist_orbital_overlap_exporter_maps_are_permutations(tmp_path):
    output = tmp_path / "overlaps.csv"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--Ntheta",
            "3",
            "--N1",
            "3",
            "--N2",
            "4",
            "--m",
            "-1.0",
            "--aM",
            "1",
            "--V0",
            "0.0",
            "--band",
            "0",
            "--output",
            str(output),
        ],
        check=True,
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT / "src")},
    )
    rows = read_rows(output)
    Norb = 12
    assert len(rows) == 3 * 3 * 2 * Norb
    for i in range(3):
        for j in range(3):
            for direction in (1, 2):
                link = [row for row in rows if int(row["i"]) == i and int(row["j"]) == j and int(row["dir"]) == direction]
                assert len(link) == Norb
                assert sorted(int(row["source_orb"]) for row in link) == list(range(Norb))
                assert sorted(int(row["target_orb"]) for row in link) == list(range(Norb))

    theta1_boundary = [row for row in rows if int(row["i"]) == 2 and int(row["j"]) == 0 and int(row["dir"]) == 1]
    assert int(theta1_boundary[0]["source_orb"]) == 0
    assert int(theta1_boundary[0]["target_orb"]) == 1
    theta2_boundary = [row for row in rows if int(row["i"]) == 0 and int(row["j"]) == 2 and int(row["dir"]) == 2]
    assert int(theta2_boundary[0]["source_orb"]) == 0
    assert int(theta2_boundary[0]["target_orb"]) == 3
