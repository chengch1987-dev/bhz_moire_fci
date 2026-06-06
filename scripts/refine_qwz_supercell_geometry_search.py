"""Refine exact spin-up QWZ supercell Chern-band geometry search."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import h5py

os.environ.setdefault("MPLCONFIGDIR", "/tmp/bhzmoire_mplconfig")

import matplotlib
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import compute_qwz_supercell_geometry as geometry_plot  # noqa: E402
import scan_qwz_supercell_chern_flatness as topology_scan  # noqa: E402
from bhzmoire.supercell import spin_up_qwz_supercell_dimension  # noqa: E402
from bhzmoire.supercell_geometry import supercell_band_geometry  # noqa: E402
from bhzmoire.supercell_topology import compute_supercell_eigenvectors  # noqa: E402


matplotlib.use("Agg")


DEFAULT_OUTPUT_PREFIX = "qwz_supercell_geometry_refinement"
REGION_A = {
    "region": "A",
    "m_values": [-1.25, -1.0, -0.75],
    "a_m_values": [7, 8, 9, 10],
    "v0_values": [0.6, 0.7, 0.8, 0.9, 1.0],
}
REGION_B = {
    "region": "B",
    "m_values": [-1.25, -1.0, -0.75],
    "a_m_values": [9, 10, 11, 12],
    "v0_values": [0.25, 0.3, 0.35, 0.4, 0.5],
}
HIGH_RES_CANDIDATES = [
    {"m": -1.0, "aM": 8, "V0": 0.8, "band": 22},
    {"m": -1.0, "aM": 10, "V0": 0.4, "band": 33},
    {"m": -1.5, "aM": 6, "V0": 0.8, "band": 24},
]
CSV_COLUMNS = [
    "source",
    "tag",
    "m",
    "aM",
    "V0",
    "Nk",
    "band",
    "dimension",
    "chern",
    "chern_rounded",
    "bandwidth",
    "gap",
    "flatness",
    "direct_lower_gap",
    "direct_upper_gap",
    "berry_mean",
    "berry_std",
    "berry_min",
    "berry_max",
    "berry_relative_std",
    "metric_trace_mean",
    "ideal_violation_mean",
    "ideal_violation_max",
    "mean_T_over_abs_mean_omega",
    "max_T_over_abs_mean_omega",
    "mean_trace_g_over_abs_mean_omega",
    "geometry_score",
    "combined_score",
    "quality",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-nk", type=int, default=15)
    parser.add_argument("--geometry-nk", type=int, default=21)
    parser.add_argument("--high-nk", type=int, default=41)
    parser.add_argument("--also-nk51", action="store_true")
    parser.add_argument("--max-bands", type=int, default=80)
    parser.add_argument("--geometry-limit", type=int, default=120)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def output_paths(output_prefix: str, root: Path = REPO_ROOT) -> dict[str, Path]:
    data_dir = root / "data" / "processed"
    figure_dir = root / "figures" / "single_particle"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    return {
        "csv": data_dir / f"{output_prefix}.csv",
        "h5": data_dir / f"{output_prefix}.h5",
        "summary": figure_dir / f"{output_prefix}_summary.txt",
        "figure_dir": figure_dir,
    }


def candidate_key(row: dict[str, object]) -> tuple[float, int, float, int]:
    return (float(row["m"]), int(row["aM"]), float(row["V0"]), int(row["band"]))


def candidate_tag(mass: float, a_m: int, v0: float, band: int) -> str:
    return (
        f"m{topology_scan.format_number(mass)}_"
        f"aM{a_m}_V0{topology_scan.format_number(v0)}_band{band}"
    )


def geometry_score(row: dict[str, object]) -> float:
    return 1.0 / (
        1.0
        + float(row["berry_relative_std"])
        + float(row["mean_T_over_abs_mean_omega"])
    )


def combined_score(row: dict[str, object]) -> float:
    return float(row["flatness"]) * geometry_score(row)


def run_region_scan(scan_nk: int, max_bands: int, *, quick: bool = False) -> list[dict[str, object]]:
    regions = [REGION_A, REGION_B]
    if quick:
        regions = [
            {
                "region": "quick",
                "m_values": [-1.0],
                "a_m_values": [8],
                "v0_values": [0.8],
            }
        ]
        max_bands = min(max_bands, 32)
        scan_nk = min(scan_nk, 9)

    rows: list[dict[str, object]] = []
    for region in regions:
        print(f"[region {region['region']}] topology scan", flush=True)
        region_rows, _ = topology_scan.scan_all(
            list(region["m_values"]),
            list(region["a_m_values"]),
            list(region["v0_values"]),
            scan_nk,
            max_bands,
            progress=True,
        )
        for row in region_rows:
            row = row.copy()
            row["region"] = region["region"]
            rows.append(row)
    return rows


def unique_isolated_chern_candidates(scan_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    candidates = [row for row in scan_rows if topology_scan.is_isolated_chern_candidate(row)]
    unique: dict[tuple[float, int, float, int], dict[str, object]] = {}
    for row in candidates:
        key = candidate_key(row)
        if key not in unique or float(row["flatness"]) > float(unique[key]["flatness"]):
            unique[key] = row
    return list(unique.values())


def compute_geometry_row(
    candidate: dict[str, object],
    nk: int,
    source: str,
) -> tuple[dict[str, object], dict[str, object]]:
    mass = float(candidate["m"])
    a_m = int(candidate["aM"])
    v0 = float(candidate["V0"])
    band = int(candidate["band"])
    tag = candidate_tag(mass, a_m, v0, band)
    mesh = compute_supercell_eigenvectors(mass, a_m, v0, nk, band=band, bands_around=1)
    result = supercell_band_geometry(mesh, a_m)
    direct_lower_gap, direct_upper_gap = geometry_plot.direct_neighbor_gaps(
        mesh.eigenvalues,
        band - mesh.band_offset,
    )
    row = {
        "source": source,
        "tag": tag,
        "m": mass,
        "aM": a_m,
        "V0": v0,
        "Nk": nk,
        "band": band,
        "dimension": spin_up_qwz_supercell_dimension(a_m),
        "chern": float(result["chern"]),
        "chern_rounded": int(np.rint(float(result["chern"]))),
        "bandwidth": float(result["bandwidth"]),
        "gap": float(result["gap"]),
        "flatness": float(result["flatness"]),
        "direct_lower_gap": direct_lower_gap,
        "direct_upper_gap": direct_upper_gap,
        "berry_relative_std": float(result["berry_relative_std"]),
        "berry_mean": float(result["berry_mean"]),
        "berry_std": float(result["berry_std"]),
        "berry_min": float(result["berry_min"]),
        "berry_max": float(result["berry_max"]),
        "metric_trace_mean": float(result["metric_trace_mean"]),
        "ideal_violation_mean": float(result["ideal_violation_mean"]),
        "ideal_violation_max": float(result["ideal_violation_max"]),
        "mean_T_over_abs_mean_omega": float(result["mean_T_over_abs_mean_omega"]),
        "max_T_over_abs_mean_omega": float(result["max_T_over_abs_mean_omega"]),
        "mean_trace_g_over_abs_mean_omega": float(result["mean_trace_g_over_abs_mean_omega"]),
        "quality": str(result["quality"]),
    }
    row["geometry_score"] = geometry_score(row)
    row["combined_score"] = combined_score(row)
    return row, {"mesh": mesh, "result": result, "row": row}


def run_refinement(
    scan_nk: int,
    geometry_nk: int,
    high_nk_values: list[int],
    max_bands: int,
    geometry_limit: int,
    *,
    quick: bool = False,
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]], list[dict[str, object]]]:
    scan_rows = run_region_scan(scan_nk, max_bands, quick=quick)
    candidates = unique_isolated_chern_candidates(scan_rows)
    candidates = preselect_geometry_candidates(candidates, geometry_limit)
    rows: list[dict[str, object]] = []
    data: dict[str, dict[str, object]] = {}
    for index, candidate in enumerate(candidates, start=1):
        print(f"[geometry {index}/{len(candidates)}] {candidate_key(candidate)} Nk={geometry_nk}", flush=True)
        row, result = compute_geometry_row(candidate, geometry_nk, f"region_{candidate.get('region', 'scan')}")
        rows.append(row)
        data[f"{row['source']}:{row['tag']}"] = result

    for nk in high_nk_values:
        for index, candidate in enumerate(HIGH_RES_CANDIDATES, start=1):
            print(f"[high-res {index}/{len(HIGH_RES_CANDIDATES)}] Nk={nk} {candidate}", flush=True)
            row, result = compute_geometry_row(candidate, nk, f"high_Nk{nk}")
            rows.append(row)
            data[f"{row['source']}:{row['tag']}"] = result
    return rows, data, scan_rows


def preselect_geometry_candidates(
    candidates: list[dict[str, object]],
    limit: int,
) -> list[dict[str, object]]:
    """Return candidates selected for expensive geometry evaluation."""

    if limit < 1:
        raise ValueError(f"geometry_limit must be positive, got {limit}.")
    return sorted(candidates, key=lambda row: float(row["flatness"]), reverse=True)[:limit]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(path: Path, rows: list[dict[str, object]]) -> None:
    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "exact spin-up QWZ supercell geometry refinement"
        handle.create_dataset("rows/tag", data=np.array([row["tag"] for row in rows], dtype=object), dtype=string_dtype)
        handle.create_dataset("rows/source", data=np.array([row["source"] for row in rows], dtype=object), dtype=string_dtype)
        handle.create_dataset("rows/quality", data=np.array([row["quality"] for row in rows], dtype=object), dtype=string_dtype)
        for column in CSV_COLUMNS:
            if column in ("tag", "source", "quality"):
                continue
            dtype = int if column in ("aM", "Nk", "band", "dimension", "chern_rounded") else float
            handle.create_dataset(f"rows/{column}", data=np.array([row[column] for row in rows], dtype=dtype))


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    region_rows = [row for row in rows if str(row["source"]).startswith("region_")]
    baseline = [
        row
        for row in region_rows
        if np.isclose(float(row["m"]), -1.0)
        and int(row["aM"]) == 8
        and np.isclose(float(row["V0"]), 0.8)
        and int(row["band"]) == 22
    ]
    baseline_score = max((float(row["combined_score"]) for row in baseline), default=np.nan)
    best_score = max((float(row["combined_score"]) for row in region_rows), default=np.nan)
    improved = bool(np.isfinite(baseline_score) and best_score > baseline_score + 1e-12)
    lines = [
        "Exact spin-up QWZ supercell refined geometry search.\n\n",
        f"region geometry rows: {len(region_rows)}\n",
        f"baseline combined score m=-1,aM=8,V0=0.8,band=22: {baseline_score:.6e}\n",
        f"best region combined score: {best_score:.6e}\n",
        f"improves over baseline: {improved}\n\n",
    ]
    lines.extend(summary_block("top candidates by Delta/W", sorted(region_rows, key=lambda row: float(row["flatness"]), reverse=True)[:20]))
    lines.extend(summary_block("top candidates by geometry score", sorted(region_rows, key=lambda row: float(row["geometry_score"]), reverse=True)[:20]))
    lines.extend(summary_block("top candidates by combined score", sorted(region_rows, key=lambda row: float(row["combined_score"]), reverse=True)[:20]))
    lines.extend(summary_block("high-resolution convergence rows", [row for row in rows if str(row["source"]).startswith("high_")]))
    path.write_text("".join(lines), encoding="ascii")


def summary_block(title: str, rows: list[dict[str, object]]) -> list[str]:
    lines = [f"[{title}]\n"]
    if not rows:
        return lines + ["none\n\n"]
    for row in rows:
        lines.append(
            f"{row['source']} {row['tag']} Nk={int(row['Nk'])} C={int(row['chern_rounded']):+d} "
            f"Delta/W={float(row['flatness']):.6e} relOmega={float(row['berry_relative_std']):.6e} "
            f"meanT/|Omega|={float(row['mean_T_over_abs_mean_omega']):.6e} "
            f"geom={float(row['geometry_score']):.6e} combined={float(row['combined_score']):.6e}\n"
        )
    lines.append("\n")
    return lines


def make_top_figures(
    figure_dir: Path,
    output_prefix: str,
    rows: list[dict[str, object]],
    data: dict[str, dict[str, object]],
) -> list[Path]:
    region_rows = [row for row in rows if str(row["source"]).startswith("region_")]
    top_rows = sorted(region_rows, key=lambda row: float(row["combined_score"]), reverse=True)[:5]
    paths: list[Path] = []
    for row in top_rows:
        key = f"{row['source']}:{row['tag']}"
        result = data[key]["result"]
        name_prefix = f"{output_prefix}_top_combined_{row['tag']}"
        paths.extend(geometry_plot.plot_heatmap(figure_dir, f"{name_prefix}_berry", result["berry_curvature"], "Berry curvature", cmap="RdBu_r", symmetric=True))
        paths.extend(geometry_plot.plot_heatmap(figure_dir, f"{name_prefix}_metric_trace", result["metric_trace"], "Tr g"))
        paths.extend(geometry_plot.plot_heatmap(figure_dir, f"{name_prefix}_ideal_violation", result["ideal_violation"], "Tr g - |Omega|", cmap="magma"))
        histogram_row = {**row, "berry_mean": result["berry_mean"]}
        paths.extend(geometry_plot.plot_berry_histogram(figure_dir, f"{name_prefix}_berry_hist", result["berry_curvature"], histogram_row))
        paths.extend(geometry_plot.plot_band_path(figure_dir, f"{name_prefix}_bands", row))
    return paths


def main() -> None:
    args = parse_args()
    paths = output_paths(args.output_prefix)
    high_nk_values = [args.high_nk]
    if args.also_nk51:
        high_nk_values.append(51)
    rows, data, _ = run_refinement(
        args.scan_nk,
        args.geometry_nk,
        high_nk_values,
        args.max_bands,
        args.geometry_limit,
        quick=args.quick,
    )
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows)
    write_summary(paths["summary"], rows)
    figure_paths = make_top_figures(paths["figure_dir"], args.output_prefix, rows, data)
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['summary']}")
    for path in figure_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
