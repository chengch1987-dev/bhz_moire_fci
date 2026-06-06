"""Tests for standard-QWZ control scan drivers."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_PATH = REPO_ROOT / "scripts" / "run_standard_qwz_spectrum_scan.py"
FLUX_PATH = REPO_ROOT / "scripts" / "run_standard_qwz_flux_spectrum_scan.py"


def write_fake_runner(path: Path) -> None:
    path.write_text(
        """#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

args = sys.argv[1:]
out = Path(args[args.index("--output") + 1])
N1 = int(args[args.index("--N1") + 1])
N2 = int(args[args.index("--N2") + 1])
Ne = int(args[args.index("--Ne") + 1])
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="ascii") as handle:
    writer = csv.writer(handle, lineterminator="\\n")
    writer.writerow(["N1","N2","Ne","Norb","K1","K2","sector_dim","level_index","energy","hermiticity_error","skipped","solver","nconv","niter"])
    level = 0
    for K2 in range(N2):
        for K1 in range(N1):
            writer.writerow([N1, N2, Ne, N1*N2, K1, K2, 5, 0, f"{0.01*level:.17g}", "0", "0", "fake", "1", "1"])
            level += 1
summary = out.with_name(out.stem + "_summary.txt")
summary.write_text(
    "N1=%d\\nN2=%d\\nNe=%d\\nNorb=%d\\ntotal_hilbert_dim=100\\nmax_sector_dim=5\\nmax_hermiticity_error=0\\nfailed_sectors=0\\nground_manifold_width=0.02\\ngap_after_three=0.01\\ngap_ratio=0.5\\nlowest_10=level,energy,K1,K2,sector_dim\\n0,0,0,0,5\\n1,0.01,1,0,5\\n2,0.02,2,0,5\\n3,0.03,0,1,5\\n"
    % (N1, N2, Ne, N1*N2),
    encoding="ascii",
)
""",
        encoding="ascii",
    )
    path.chmod(path.stat().st_mode | 0o111)


def env() -> dict[str, str]:
    values = os.environ.copy()
    values["PYTHONPATH"] = str(REPO_ROOT / "src")
    return values


def test_mini_standard_qwz_spectrum_scan_writes_summary(tmp_path):
    runner = tmp_path / "fake_runner.py"
    write_fake_runner(runner)
    output_dir = tmp_path / "scan"
    subprocess.run(
        [
            sys.executable,
            str(SCAN_PATH),
            "--systems",
            "3x4:4",
            "--interactions",
            "gaussian",
            "--alphas",
            "10",
            "--band-mode",
            "flat",
            "--q-length-scales",
            "8",
            "--runner",
            str(runner),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
        env=env(),
    )
    summary_csv = output_dir / "scan_summary.csv"
    assert summary_csv.exists()
    with summary_csv.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert {"gap_ratio", "q_length_scale", "band_chern_fhs_nk31"} <= set(rows[0])
    assert np.isfinite(float(rows[0]["gap_ratio"]))


def test_mini_standard_qwz_flux_scan_writes_gap_csv(tmp_path):
    runner = tmp_path / "fake_runner.py"
    write_fake_runner(runner)
    output_dir = tmp_path / "flux"
    subprocess.run(
        [
            sys.executable,
            str(FLUX_PATH),
            "--N1",
            "3",
            "--N2",
            "4",
            "--Ne",
            "4",
            "--num-theta",
            "3",
            "--theta-direction",
            "theta2",
            "--q-length-scale",
            "8",
            "--runner",
            str(runner),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
        env=env(),
    )
    gap_csv = output_dir / "flux_gap_summary.csv"
    assert gap_csv.exists()
    with gap_csv.open(newline="", encoding="ascii") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert {"theta_index", "theta1", "theta2", "gap_ratio"} <= set(rows[0])
    assert all(np.isfinite(float(row["gap_ratio"])) for row in rows)
