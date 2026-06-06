"""Tests for the QWZ many-body Chern scan driver."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_qwz_manybody_chern_scan.py"


def write_fake_chern_executable(path: Path) -> None:
    path.write_text(
        """#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

args = sys.argv[1:]
prefix = Path(args[args.index("--output-prefix") + 1])
prefix.parent.mkdir(parents=True, exist_ok=True)
(prefix.with_name(prefix.name + "_grid_diagnostics.csv")).write_text(
    "i,j,theta1,theta2,E0,E1,E2,E3,ground_manifold_width,gap_after_three,gap_ratio,K1_0,K2_0,K1_1,K2_1,K1_2,K2_2,max_hermiticity_error,nconv_min\\n"
    "0,0,0,0,0,0.1,0.2,0.5,0.2,0.3,1.5,0,0,1,0,2,0,0,3\\n",
    encoding="ascii",
)
(prefix.with_name(prefix.name + "_link_diagnostics.csv")).write_text(
    "i,j,dir,abs_det,arg_det\\n0,0,theta1,1,0\\n0,0,theta2,1,0\\n",
    encoding="ascii",
)
(prefix.with_name(prefix.name + "_plaquettes.csv")).write_text(
    "i,j,berry_phase\\n0,0,0\\n",
    encoding="ascii",
)
(prefix.with_name(prefix.name + "_report.md")).write_text(
    "# Many-Body Non-Abelian Chern Diagnostic\\n\\n- computed Chern number: 0\\n",
    encoding="ascii",
)
print("chern=0")
""",
        encoding="ascii",
    )
    path.chmod(path.stat().st_mode | 0o111)


def test_manybody_chern_scan_manifest_and_outputs(tmp_path):
    fake_chern = tmp_path / "fake_chern.py"
    write_fake_chern_executable(fake_chern)
    output_dir = tmp_path / "manybody_chern"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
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
            "--Ne",
            "4",
            "--m",
            "-1.0",
            "--aM",
            "1",
            "--V0",
            "0.0",
            "--band",
            "0",
            "--manifold-size",
            "3",
            "--chern-executable",
            str(fake_chern),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
        env=env,
    )

    manifest = output_dir / "chern_manifest_Ntheta3.csv"
    assert manifest.exists()
    with manifest.open(newline="", encoding="ascii") as handle:
        manifest_rows = list(csv.DictReader(handle))
    assert len(manifest_rows) == 9

    prefix = output_dir / "chern_Ntheta3"
    grid_csv = prefix.with_name(prefix.name + "_grid_diagnostics.csv")
    link_csv = prefix.with_name(prefix.name + "_link_diagnostics.csv")
    plaquette_csv = prefix.with_name(prefix.name + "_plaquettes.csv")
    report = prefix.with_name(prefix.name + "_report.md")
    for path in (grid_csv, link_csv, plaquette_csv, report):
        assert path.exists()

    with grid_csv.open(newline="", encoding="ascii") as handle:
        grid_rows = list(csv.DictReader(handle))
    assert {
        "i",
        "j",
        "theta1",
        "theta2",
        "E0",
        "E1",
        "E2",
        "E3",
        "gap_after_three",
        "gap_ratio",
        "max_hermiticity_error",
        "nconv_min",
    } <= set(grid_rows[0])
    assert np.isfinite(float(grid_rows[0]["gap_ratio"]))
    assert "computed Chern number: 0" in report.read_text(encoding="ascii")
