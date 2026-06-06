"""Tests for projected-QWZ flux spectrum scan support."""

from __future__ import annotations

import csv
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORTER_PATH = REPO_ROOT / "scripts" / "export_qwz_projected_interaction_for_ed.py"
SCAN_PATH = REPO_ROOT / "scripts" / "run_qwz_flux_spectrum_scan.py"

EXPORTER_SPEC = importlib.util.spec_from_file_location("export_qwz_projected_interaction_for_ed", EXPORTER_PATH)
exporter = importlib.util.module_from_spec(EXPORTER_SPEC)
sys.modules["export_qwz_projected_interaction_for_ed"] = exporter
assert EXPORTER_SPEC.loader is not None
EXPORTER_SPEC.loader.exec_module(exporter)


def metadata_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="ascii").splitlines() if line.startswith("#")]


def test_twisted_exporter_writes_theta_metadata(tmp_path):
    for theta1 in (0.0, 0.1):
        prefix = tmp_path / f"theta_{theta1:g}" / "qwz_projected"
        result = exporter.build_export(N1=3, N2=4, Ne=4, m=-1.0, aM=1, V0=0.0, band=0, theta1=theta1, theta2=0.0)
        one_body, two_body, summary = exporter.write_outputs(
            prefix,
            result,
            metadata={
                "model": "qwz_projected_oneband",
                "theta1": f"{theta1:.17g}",
                "theta2": "0",
                "momentum_convention": "twisted",
            },
        )
        assert one_body.exists()
        assert two_body.exists()
        assert summary.exists()
        assert any(line == f"# theta1={theta1:.17g}" for line in metadata_lines(one_body))
        text = summary.read_text(encoding="ascii")
        assert f"theta1={theta1}" in text
        assert "theta2=0.0" in text


def test_nonzero_twist_form_factor_diagnostics_are_small():
    result = exporter.build_export(N1=3, N2=4, Ne=4, m=-1.0, aM=1, V0=0.0, band=0, theta1=0.1, theta2=0.0)
    assert np.isfinite(float(result.summary["lambda_abs_mean"]))
    assert float(result.summary["form_factor_hermiticity_error"]) < 1e-10
    assert np.max(np.abs(result.form_factors[:, :, 0, 0] - 1.0)) < 1e-10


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
    "N1=%d\\nN2=%d\\nNe=%d\\nNorb=%d\\nfailed_sectors=0\\nground_manifold_width=0.02\\ngap_after_three=0.01\\ngap_ratio=0.5\\n"
    % (N1, N2, Ne, N1*N2),
    encoding="ascii",
)
""",
        encoding="ascii",
    )
    path.chmod(path.stat().st_mode | 0o111)


def test_tiny_flux_scan_outputs_required_columns_and_finite_energies(tmp_path):
    runner = tmp_path / "fake_runner.py"
    write_fake_runner(runner)
    output_dir = tmp_path / "flux"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    subprocess.run(
        [
            sys.executable,
            str(SCAN_PATH),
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
            "--num-theta",
            "3",
            "--runner",
            str(runner),
            "--output-dir",
            str(output_dir),
        ],
        check=True,
        cwd=REPO_ROOT,
        env=env,
    )
    spectrum_csv = output_dir / "flux_spectrum_summary.csv"
    gap_csv = output_dir / "flux_gap_summary.csv"
    assert spectrum_csv.exists()
    assert gap_csv.exists()

    with spectrum_csv.open(newline="", encoding="ascii") as handle:
        spectrum_rows = list(csv.DictReader(handle))
    with gap_csv.open(newline="", encoding="ascii") as handle:
        gap_rows = list(csv.DictReader(handle))

    assert {"theta_index", "theta1", "theta2", "global_level", "energy", "K1", "K2", "sector_dim"} <= set(spectrum_rows[0])
    assert {"theta_index", "E0", "E1", "E2", "E3", "ground_manifold_width", "gap_after_three", "gap_ratio", "lowest3_sectors"} <= set(gap_rows[0])
    assert all(np.isfinite(float(row["energy"])) for row in spectrum_rows)
    assert all(np.isfinite(float(row["gap_ratio"])) for row in gap_rows)
