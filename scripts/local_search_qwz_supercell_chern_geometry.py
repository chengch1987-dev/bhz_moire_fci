"""Targeted local search for exact spin-up QWZ supercell Chern-band geometry."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import NamedTuple

import h5py

os.environ.setdefault("MPLCONFIGDIR", "/tmp/bhzmoire_mplconfig")

import matplotlib
import numpy as np
import scipy.linalg


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import validate_qwz_supercell_top_candidates as validation  # noqa: E402
from bhzmoire.plane_wave import uniform_mbz_mesh  # noqa: E402
from bhzmoire.supercell import spin_up_qwz_supercell_dimension, spin_up_qwz_supercell_hamiltonian  # noqa: E402
from bhzmoire.supercell_geometry import supercell_band_geometry  # noqa: E402
from bhzmoire.supercell_topology import SupercellBandMesh, fhs_chern_from_vectors, supercell_sewing_matrices  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUTPUT_PREFIX = "qwz_supercell_local_search_chern_geometry"
BEST_BASELINE = {"m": -1.25, "aM": 7, "V0": 0.8, "band": 73}
CSV_COLUMNS = [
    "region",
    "tag",
    "m",
    "aM",
    "V0",
    "Nk_topology",
    "Nk_geometry",
    "band",
    "dimension",
    "chern",
    "chern_rounded",
    "chern_no_sewing",
    "bandwidth",
    "gap",
    "flatness",
    "direct_lower_gap",
    "direct_upper_gap",
    "geometry_evaluated",
    "berry_mean",
    "berry_std",
    "berry_relative_std",
    "metric_trace_mean",
    "ideal_violation_mean",
    "ideal_violation_max",
    "mean_T_over_abs_mean_omega",
    "max_T_over_abs_mean_omega",
    "mean_trace_g_over_abs_mean_omega",
    "score_old",
    "score_strict",
    "score_geometry_first",
]


class SearchRegion(NamedTuple):
    name: str
    m_values: list[float]
    a_m_values: list[int]
    v0_values: list[float]
    band_min: int
    band_max: int


def default_regions() -> list[SearchRegion]:
    return [
        SearchRegion(
            "A",
            [-1.40, -1.35, -1.30, -1.25, -1.20, -1.15, -1.10],
            [6, 7, 8],
            [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
            40,
            95,
        ),
        SearchRegion(
            "B",
            [-1.20, -1.10, -1.00, -0.90, -0.80],
            [7, 8, 9],
            [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85],
            10,
            70,
        ),
        SearchRegion(
            "C",
            [-0.90, -0.80, -0.75, -0.70, -0.60],
            [8, 9, 10],
            [0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
            10,
            60,
        ),
    ]


def quick_regions() -> list[SearchRegion]:
    return [SearchRegion("quick", [-1.25], [7], [0.8], 70, 75)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--nk-topology", type=int, default=15)
    parser.add_argument("--nk-geometry", type=int, default=21)
    parser.add_argument("--max-geometry-candidates", type=int, default=300)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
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


def band_window(region: SearchRegion, dimension: int) -> tuple[int, int]:
    return max(0, region.band_min), min(dimension - 1, region.band_max)


def candidate_tag(mass: float, a_m: int, v0: float, band: int) -> str:
    return (
        f"m{validation.format_number(mass)}_"
        f"aM{a_m}_V0{validation.format_number(v0)}_band{band}"
    )


def run_topology_screen(regions: list[SearchRegion], nk: int, *, progress: bool = True) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    total = sum(len(r.m_values) * len(r.a_m_values) * len(r.v0_values) for r in regions)
    step = 0
    for region in regions:
        for mass in region.m_values:
            for a_m in region.a_m_values:
                for v0 in region.v0_values:
                    step += 1
                    if progress:
                        print(f"[screen {step}/{total}] region={region.name} m={mass:g} aM={a_m} V0={v0:g}", flush=True)
                    rows.extend(screen_parameter_point(region, mass, a_m, v0, nk))
    return rows


def screen_parameter_point(region: SearchRegion, mass: float, a_m: int, v0: float, nk: int) -> list[dict[str, object]]:
    dim = spin_up_qwz_supercell_dimension(a_m)
    band_min, band_max = band_window(region, dim)
    if band_min > band_max:
        return []
    subset_lower = max(0, band_min - 1)
    subset_upper = min(dim - 1, band_max + 1)
    local_offset = subset_lower
    n_selected = subset_upper - subset_lower + 1
    mesh = uniform_mbz_mesh(nk, float(a_m))
    values = np.empty((nk, nk, n_selected), dtype=float)
    vectors = np.empty((nk, nk, n_selected, dim), dtype=complex)
    for ix in range(nk):
        for iy in range(nk):
            kx, ky = mesh[ix, iy]
            point_values, point_vectors = scipy.linalg.eigh(
                spin_up_qwz_supercell_hamiltonian(kx, ky, mass, a_m, v0),
                subset_by_index=(subset_lower, subset_upper),
            )
            values[ix, iy] = point_values
            vectors[ix, iy] = point_vectors.T
    vectors = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
    sx, sy = supercell_sewing_matrices(a_m)
    candidate_rows: list[dict[str, object]] = []
    for band in range(band_min, band_max + 1):
        local_band = band - local_offset
        chern, _ = safe_chern(vectors[:, :, local_band, :], sx=sx, sy=sy)
        chern_rounded = int(np.rint(chern)) if np.isfinite(chern) else 0
        metrics = band_metrics(values, local_band)
        if metrics["gap"] > 0.0 and np.isfinite(chern) and abs(chern - chern_rounded) < 1e-6 and abs(chern_rounded) == 1:
            chern_no_sewing, _ = safe_chern(vectors[:, :, local_band, :])
            candidate_rows.append(
                {
                    "region": region.name,
                    "tag": candidate_tag(mass, a_m, v0, band),
                    "m": mass,
                    "aM": a_m,
                    "V0": v0,
                    "Nk_topology": nk,
                    "Nk_geometry": np.nan,
                    "band": band,
                    "dimension": dim,
                    "chern": chern,
                    "chern_rounded": chern_rounded,
                    "chern_no_sewing": chern_no_sewing,
                    **metrics,
                    "geometry_evaluated": False,
                    **empty_geometry_fields(),
                }
            )
    return retain_screened_candidates(candidate_rows)


def retain_screened_candidates(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    if not rows:
        return []
    top20 = set(id(row) for row in sorted(rows, key=lambda row: float(row["flatness"]), reverse=True)[:20])
    return [row for row in rows if float(row["flatness"]) > 2.0 or id(row) in top20]


def safe_chern(vectors: np.ndarray, *, sx: np.ndarray | None = None, sy: np.ndarray | None = None) -> tuple[float, np.ndarray | None]:
    try:
        return fhs_chern_from_vectors(vectors, sx=sx, sy=sy)
    except ValueError:
        return np.nan, None


def band_metrics(values: np.ndarray, local_band: int) -> dict[str, float]:
    flat = values.reshape(-1, values.shape[-1])
    band_min = np.min(flat, axis=0)
    band_max = np.max(flat, axis=0)
    lower_gap = np.nan
    upper_gap = np.nan
    direct_lower_gap = np.nan
    direct_upper_gap = np.nan
    if local_band > 0:
        lower_gap = float(band_min[local_band] - band_max[local_band - 1])
        direct_lower_gap = float(np.min(values[:, :, local_band] - values[:, :, local_band - 1]))
    if local_band + 1 < values.shape[-1]:
        upper_gap = float(band_min[local_band + 1] - band_max[local_band])
        direct_upper_gap = float(np.min(values[:, :, local_band + 1] - values[:, :, local_band]))
    gap = float(np.nanmin([lower_gap, upper_gap]))
    bandwidth = float(band_max[local_band] - band_min[local_band])
    flatness = gap / bandwidth if bandwidth > 0.0 else np.nan
    return {
        "bandwidth": bandwidth,
        "gap": gap,
        "flatness": float(flatness),
        "direct_lower_gap": direct_lower_gap,
        "direct_upper_gap": direct_upper_gap,
    }


def empty_geometry_fields() -> dict[str, float]:
    return {
        "berry_mean": np.nan,
        "berry_std": np.nan,
        "berry_relative_std": np.nan,
        "metric_trace_mean": np.nan,
        "ideal_violation_mean": np.nan,
        "ideal_violation_max": np.nan,
        "mean_T_over_abs_mean_omega": np.nan,
        "max_T_over_abs_mean_omega": np.nan,
        "mean_trace_g_over_abs_mean_omega": np.nan,
        "score_old": np.nan,
        "score_strict": np.nan,
        "score_geometry_first": np.nan,
    }


def select_geometry_candidates(rows: list[dict[str, object]], max_candidates: int) -> list[dict[str, object]]:
    selected: dict[tuple[float, int, float, int], dict[str, object]] = {}
    for row in sorted(rows, key=lambda item: float(item["flatness"]), reverse=True)[:200]:
        selected[row_key(row)] = row
    for row in sorted(rows, key=lambda item: float(item["bandwidth"]))[:100]:
        selected[row_key(row)] = row
    for row in rows:
        if near_best_parameter_point(row):
            selected[row_key(row)] = row
    ordered = sorted(selected.values(), key=lambda item: float(item["flatness"]), reverse=True)
    return ordered[:max_candidates]


def row_key(row: dict[str, object]) -> tuple[float, int, float, int]:
    return (float(row["m"]), int(row["aM"]), float(row["V0"]), int(row["band"]))


def near_best_parameter_point(row: dict[str, object]) -> bool:
    return (
        abs(float(row["m"]) + 1.25) <= 0.05
        and int(row["aM"]) == 7
        and abs(float(row["V0"]) - 0.8) <= 0.05
    )


def evaluate_geometry(rows: list[dict[str, object]], nk_geometry: int, *, progress: bool = True) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    evaluated: list[dict[str, object]] = []
    card_data: dict[str, dict[str, object]] = {}
    for index, row in enumerate(rows, start=1):
        if progress:
            print(f"[geometry {index}/{len(rows)}] {row['tag']}", flush=True)
        mass = float(row["m"])
        a_m = int(row["aM"])
        v0 = float(row["V0"])
        band = int(row["band"])
        mesh = compute_mesh(mass, a_m, v0, nk_geometry, band)
        result = supercell_band_geometry(mesh, a_m)
        local_band = band - mesh.band_offset
        direct_lower_gap, direct_upper_gap = validation.direct_neighbor_gaps(mesh.eigenvalues, local_band)
        score_values = validation.scores(float(result["flatness"]), float(result["berry_relative_std"]), float(result["mean_T_over_abs_mean_omega"]))
        updated = {
            **row,
            "Nk_geometry": nk_geometry,
            "chern": float(result["chern"]),
            "chern_rounded": int(np.rint(float(result["chern"]))),
            "bandwidth": float(result["bandwidth"]),
            "gap": float(result["gap"]),
            "flatness": float(result["flatness"]),
            "direct_lower_gap": direct_lower_gap,
            "direct_upper_gap": direct_upper_gap,
            "geometry_evaluated": True,
            "berry_mean": float(result["berry_mean"]),
            "berry_std": float(result["berry_std"]),
            "berry_relative_std": float(result["berry_relative_std"]),
            "metric_trace_mean": float(result["metric_trace_mean"]),
            "ideal_violation_mean": float(result["ideal_violation_mean"]),
            "ideal_violation_max": float(result["ideal_violation_max"]),
            "mean_T_over_abs_mean_omega": float(result["mean_T_over_abs_mean_omega"]),
            "max_T_over_abs_mean_omega": float(result["max_T_over_abs_mean_omega"]),
            "mean_trace_g_over_abs_mean_omega": float(result["mean_trace_g_over_abs_mean_omega"]),
            **score_values,
        }
        evaluated.append(updated)
        card_data[str(updated["tag"])] = {"row": updated, "mesh": mesh, "result": result}
    return evaluated, card_data


def compute_mesh(mass: float, a_m: int, v0: float, nk: int, band: int) -> SupercellBandMesh:
    from bhzmoire.supercell_topology import compute_supercell_eigenvectors

    return compute_supercell_eigenvectors(mass, a_m, v0, nk, band=band, bands_around=1)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(path: Path, rows: list[dict[str, object]]) -> None:
    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "exact spin-up QWZ local Chern geometry search"
        handle.create_dataset("rows/tag", data=np.array([row["tag"] for row in rows], dtype=object), dtype=string_dtype)
        handle.create_dataset("rows/region", data=np.array([row["region"] for row in rows], dtype=object), dtype=string_dtype)
        for column in CSV_COLUMNS:
            if column in ("tag", "region"):
                continue
            if column in ("aM", "Nk_topology", "band", "dimension", "chern_rounded"):
                dtype = int
            elif column == "geometry_evaluated":
                dtype = bool
            else:
                dtype = float
            handle.create_dataset(f"rows/{column}", data=np.array([row[column] for row in rows], dtype=dtype))


def write_summary(path: Path, rows: list[dict[str, object]], screened_count: int) -> None:
    evaluated = [row for row in rows if bool(row["geometry_evaluated"])]
    baseline_score = max((float(row["score_geometry_first"]) for row in evaluated if row_key(row) == (-1.25, 7, 0.8, 73)), default=np.nan)
    best_score = max((float(row["score_geometry_first"]) for row in evaluated), default=np.nan)
    lines = [
        "Exact spin-up QWZ local Chern geometry search.\n\n",
        f"isolated C=+/-1 screened candidates: {screened_count}\n",
        f"geometry-evaluated candidates: {len(evaluated)}\n",
        f"baseline score_geometry_first: {baseline_score:.6e}\n",
        f"best score_geometry_first: {best_score:.6e}\n",
        f"improves over baseline: {bool(np.isfinite(baseline_score) and best_score > baseline_score + 1e-12)}\n\n",
    ]
    for title, key, reverse in [
        ("top 20 by Delta/W", "flatness", True),
        ("top 20 by score_strict", "score_strict", True),
        ("top 20 by score_geometry_first", "score_geometry_first", True),
    ]:
        lines.append(f"[{title}]\n")
        for row in sorted(evaluated, key=lambda item: float(item[key]), reverse=reverse)[:20]:
            lines.append(summary_line(row))
        lines.append("\n")
    good = [
        row for row in evaluated
        if float(row["flatness"]) > 5.0
        and float(row["berry_relative_std"]) < 0.5
        and float(row["mean_T_over_abs_mean_omega"]) < 0.25
    ]
    lines.append(f"candidates satisfying Delta/W>5, relOmega<0.5, meanTnorm<0.25: {len(good)}\n")
    for row in sorted(good, key=lambda item: float(item["score_geometry_first"]), reverse=True):
        lines.append(summary_line(row))
    path.write_text("".join(lines), encoding="ascii")


def summary_line(row: dict[str, object]) -> str:
    return (
        f"{row['region']} {row['tag']} C={int(row['chern_rounded']):+d} "
        f"Delta/W={float(row['flatness']):.6e} relOmega={float(row['berry_relative_std']):.6e} "
        f"meanTnorm={float(row['mean_T_over_abs_mean_omega']):.6e} "
        f"strict={float(row['score_strict']):.6e} geom_first={float(row['score_geometry_first']):.6e}\n"
    )


def make_figures(figure_dir: Path, rows: list[dict[str, object]], card_data: dict[str, dict[str, object]], output_prefix: str) -> list[Path]:
    evaluated = [row for row in rows if bool(row["geometry_evaluated"])]
    paths: list[Path] = []
    paths.extend(scatter_plot(figure_dir, output_prefix, evaluated, "berry_relative_std", "mean_T_over_abs_mean_omega", "flatness_vs_relOmega", "relOmega", "meanTnorm"))
    paths.extend(scatter_plot(figure_dir, output_prefix, evaluated, "mean_T_over_abs_mean_omega", "berry_relative_std", "flatness_vs_meanTnorm", "meanTnorm", "relOmega"))
    paths.extend(score_by_band_plot(figure_dir, output_prefix, evaluated))
    paths.extend(region_a_heatmaps(figure_dir, output_prefix, evaluated))
    for row in sorted(evaluated, key=lambda item: float(item["score_geometry_first"]), reverse=True)[:10]:
        data = card_data[str(row["tag"])]
        card_row = {**data["row"], "Nk": int(data["row"]["Nk_geometry"])}
        paths.extend(
            validation.make_candidate_card(
                figure_dir,
                str(row["tag"]),
                {**data, "row": card_row},
                output_prefix=output_prefix,
            )
        )
    return paths


def scatter_plot(
    figure_dir: Path,
    output_prefix: str,
    rows: list[dict[str, object]],
    x_key: str,
    color_key: str,
    suffix: str,
    xlabel: str,
    color_label: str,
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(5.8, 4.2), constrained_layout=True)
    x = np.array([float(row[x_key]) for row in rows])
    y = np.array([float(row["flatness"]) for row in rows])
    c = np.array([float(row[color_key]) for row in rows])
    scatter = ax.scatter(x, y, c=c, s=28, cmap="viridis", edgecolor="none")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Delta/W")
    ax.grid(alpha=0.25)
    fig.colorbar(scatter, ax=ax, label=color_label)
    return save_figure(fig, figure_dir, f"{output_prefix}_{suffix}")


def score_by_band_plot(figure_dir: Path, output_prefix: str, rows: list[dict[str, object]]) -> list[Path]:
    top_params = []
    for key in sorted({(float(r["m"]), int(r["aM"]), float(r["V0"])) for r in rows}):
        selected = [r for r in rows if (float(r["m"]), int(r["aM"]), float(r["V0"])) == key]
        top_params.append((max(float(r["score_strict"]) for r in selected), key))
    fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    for _, key in sorted(top_params, reverse=True)[:6]:
        selected = sorted([r for r in rows if (float(r["m"]), int(r["aM"]), float(r["V0"])) == key], key=lambda r: int(r["band"]))
        ax.plot([int(r["band"]) for r in selected], [float(r["score_strict"]) for r in selected], marker="o", lw=1.2, label=f"m={key[0]:g},aM={key[1]},V0={key[2]:g}")
    ax.set_xlabel("band")
    ax.set_ylabel("score_strict")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7)
    return save_figure(fig, figure_dir, f"{output_prefix}_score_strict_by_band")


def region_a_heatmaps(figure_dir: Path, output_prefix: str, rows: list[dict[str, object]]) -> list[Path]:
    paths: list[Path] = []
    region_rows = [r for r in rows if str(r["region"]) == "A"]
    for score_key in ("score_strict", "score_geometry_first"):
        for a_m in sorted({int(r["aM"]) for r in region_rows}):
            selected = [r for r in region_rows if int(r["aM"]) == a_m]
            if not selected:
                continue
            m_values = sorted({float(r["m"]) for r in selected})
            v_values = sorted({float(r["V0"]) for r in selected})
            grid = np.full((len(m_values), len(v_values)), np.nan)
            for im, mass in enumerate(m_values):
                for iv, v0 in enumerate(v_values):
                    candidates = [r for r in selected if np.isclose(float(r["m"]), mass) and np.isclose(float(r["V0"]), v0)]
                    if candidates:
                        grid[im, iv] = max(float(r[score_key]) for r in candidates)
            fig, ax = plt.subplots(figsize=(5.2, 4.0), constrained_layout=True)
            image = ax.imshow(grid.T, origin="lower", aspect="auto", interpolation="nearest")
            ax.set_xticks(np.arange(len(m_values)))
            ax.set_xticklabels([f"{m:g}" for m in m_values], rotation=45, ha="right")
            ax.set_yticks(np.arange(len(v_values)))
            ax.set_yticklabels([f"{v:g}" for v in v_values])
            ax.set_xlabel("m")
            ax.set_ylabel("V0")
            ax.set_title(f"Region A aM={a_m} {score_key}")
            fig.colorbar(image, ax=ax, label=score_key)
            paths.extend(save_figure(fig, figure_dir, f"{output_prefix}_regionA_aM{a_m}_{score_key}"))
    return paths


def save_figure(fig: plt.Figure, figure_dir: Path, name: str) -> list[Path]:
    paths = [figure_dir / f"{name}.pdf", figure_dir / f"{name}.png"]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def run_search(
    regions: list[SearchRegion],
    nk_topology: int,
    nk_geometry: int,
    max_geometry_candidates: int,
    *,
    progress: bool = True,
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]], int]:
    screened = run_topology_screen(regions, nk_topology, progress=progress)
    selected = select_geometry_candidates(screened, max_geometry_candidates)
    evaluated, card_data = evaluate_geometry(selected, nk_geometry, progress=progress)
    return evaluated, card_data, len(screened)


def main() -> None:
    args = parse_args()
    regions = quick_regions() if args.quick else default_regions()
    nk_topology = 9 if args.quick else args.nk_topology
    nk_geometry = 9 if args.quick else args.nk_geometry
    max_geometry = min(args.max_geometry_candidates, 30) if args.quick else args.max_geometry_candidates
    paths = output_paths(args.output_prefix)
    rows, card_data, screened_count = run_search(regions, nk_topology, nk_geometry, max_geometry)
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows)
    write_summary(paths["summary"], rows, screened_count)
    figure_paths = make_figures(paths["figure_dir"], rows, card_data, args.output_prefix)
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['summary']}")
    for path in figure_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
