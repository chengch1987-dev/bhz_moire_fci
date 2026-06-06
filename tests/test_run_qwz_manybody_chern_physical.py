"""Tests for physical-overlap mode in the QWZ many-body Chern driver."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_qwz_manybody_chern_scan.py"


def write_fake_chern(path: Path) -> None:
    path.write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path
args = sys.argv[1:]
prefix = Path(args[args.index("--output-prefix") + 1])
mode = args[args.index("--overlap-mode") + 1]
assert mode == "physical"
assert "--orbital-overlap-csv" in args
prefix.parent.mkdir(parents=True, exist_ok=True)
(prefix.with_name(prefix.name + "_grid_diagnostics.csv")).write_text("i,j,theta1,theta2,E0,E1,E2,E3,ground_manifold_width,gap_after_three,gap_ratio,K1_0,K2_0,K1_1,K2_1,K1_2,K2_2,max_hermiticity_error,nconv_min\\n0,0,0,0,0,0,0,1,0,1,1,0,0,0,0,0,0,0,1\\n", encoding="ascii")
(prefix.with_name(prefix.name + "_link_diagnostics.csv")).write_text("i,j,dir,abs_det,arg_det\\n0,0,theta1,1,0\\n", encoding="ascii")
(prefix.with_name(prefix.name + "_plaquettes.csv")).write_text("i,j,berry_phase\\n0,0,0\\n", encoding="ascii")
(prefix.with_name(prefix.name + "_report.md")).write_text("# report\\n- physical Chern number: 0\\n", encoding="ascii")
print("chern=0")
""",
        encoding="ascii",
    )
    path.chmod(path.stat().st_mode | 0o111)


def test_physical_mode_generates_orbital_overlaps_and_physical_outputs(tmp_path):
    fake = tmp_path / "fake_chern.py"
    write_fake_chern(fake)
    output_dir = tmp_path / "chern"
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
            "--overlap-mode",
            "physical",
            "--chern-executable",
            str(fake),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
        env=env,
    )
    manifest = output_dir / "chern_manifest_Ntheta3.csv"
    overlap_csv = output_dir / "qwz_twist_orbital_overlaps_Ntheta3.csv"
    report = output_dir / "chern_Ntheta3_physical_report.md"
    assert manifest.exists()
    assert overlap_csv.exists()
    assert report.exists()
    with manifest.open(newline="", encoding="ascii") as handle:
        assert len(list(csv.DictReader(handle))) == 9
    assert "physical Chern number" in report.read_text(encoding="ascii")
