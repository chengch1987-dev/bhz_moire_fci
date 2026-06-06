"""Validate top exact spin-up QWZ supercell Chern-band candidates."""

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
import scipy.linalg


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bhzmoire.plane_wave import square_mbz_path  # noqa: E402
from bhzmoire.supercell import spin_up_qwz_supercell_dimension, spin_up_qwz_supercell_hamiltonian  # noqa: E402
from bhzmoire.supercell_geometry import supercell_band_geometry  # noqa: E402
from bhzmoire.supercell_topology import compute_supercell_eigenvectors, fhs_chern_from_vectors  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUTPUT_PREFIX = "qwz_supercell_top_candidate_validation"
DEFAULT_NK_VALUES = [31, 41, 51, 61]
DEFAULT_CANDIDATES = [
    {"m": -1.25, "aM": 7, "V0": 0.8, "band": 73},
    {"m": -1.0, "aM": 8, "V0": 0.7, "band": 45},
    {"m": -1.0, "aM": 8, "V0": 0.8, "band": 22},
    {"m": -1.0, "aM": 10, "V0": 0.5, "band": 33},
    {"m": -0.75, "aM": 9, "V0": 0.9, "band": 30},
]
CSV_COLUMNS = [
    "tag",
    "m",
    "aM",
    "V0",
    "Nk",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk-values", default=" ".join(map(str, DEFAULT_NK_VALUES)))
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--candidates-file", type=Path)
    return parser.parse_args()


def parse_int_list(text: str) -> list[int]:
    values = [part.strip() for part in text.replace(",", " ").split() if part.strip()]
    if not values:
        raise ValueError("Expected at least one Nk value.")
    return [int(value) for value in values]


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


def load_candidates(path: Path | None) -> list[dict[str, float | int]]:
    if path is None:
        return [candidate.copy() for candidate in DEFAULT_CANDIDATES]
    rows = []
    with path.open(newline="", encoding="ascii") as handle:
        for row in csv.DictReader(handle):
            rows.append({"m": float(row["m"]), "aM": int(row["aM"]), "V0": float(row["V0"]), "band": int(row["band"])})
    if not rows:
        raise ValueError(f"No candidates found in {path}.")
    return rows


def format_number(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def candidate_tag(candidate: dict[str, float | int]) -> str:
    return (
        f"m{format_number(float(candidate['m']))}_"
        f"aM{int(candidate['aM'])}_V0{format_number(float(candidate['V0']))}_"
        f"band{int(candidate['band'])}"
    )


def scores(flatness: float, rel_omega: float, mean_t_norm: float) -> dict[str, float]:
    return {
        "score_old": flatness / (1.0 + rel_omega + mean_t_norm),
        "score_strict": flatness / (((1.0 + rel_omega) ** 2) * (1.0 + mean_t_norm)),
        "score_geometry_first": flatness / (((1.0 + 2.0 * rel_omega) ** 2) * (1.0 + mean_t_norm)),
    }


def run_validation(
    candidates: list[dict[str, float | int]],
    nk_values: list[int],
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    rows: list[dict[str, object]] = []
    card_data: dict[str, dict[str, object]] = {}
    largest_nk = max(nk_values)
    total = len(candidates) * len(nk_values)
    step = 0
    for candidate in candidates:
        for nk in nk_values:
            step += 1
            tag = candidate_tag(candidate)
            print(f"[{step}/{total}] {tag}, Nk={nk}", flush=True)
            row, data = compute_candidate(candidate, nk)
            rows.append(row)
            if nk == largest_nk:
                card_data[tag] = data
    return rows, card_data


def compute_candidate(candidate: dict[str, float | int], nk: int) -> tuple[dict[str, object], dict[str, object]]:
    mass = float(candidate["m"])
    a_m = int(candidate["aM"])
    v0 = float(candidate["V0"])
    band = int(candidate["band"])
    tag = candidate_tag(candidate)
    mesh = compute_supercell_eigenvectors(mass, a_m, v0, nk, band=band, bands_around=1)
    result = supercell_band_geometry(mesh, a_m)
    local_band = band - mesh.band_offset
    chern_no_sewing, _ = fhs_chern_from_vectors(mesh.eigenvectors[:, :, local_band, :])
    direct_lower_gap, direct_upper_gap = direct_neighbor_gaps(mesh.eigenvalues, local_band)
    score_values = scores(
        float(result["flatness"]),
        float(result["berry_relative_std"]),
        float(result["mean_T_over_abs_mean_omega"]),
    )
    row = {
        "tag": tag,
        "m": mass,
        "aM": a_m,
        "V0": v0,
        "Nk": nk,
        "band": band,
        "dimension": spin_up_qwz_supercell_dimension(a_m),
        "chern": float(result["chern"]),
        "chern_rounded": int(np.rint(float(result["chern"]))),
        "chern_no_sewing": float(chern_no_sewing),
        "bandwidth": float(result["bandwidth"]),
        "gap": float(result["gap"]),
        "flatness": float(result["flatness"]),
        "direct_lower_gap": direct_lower_gap,
        "direct_upper_gap": direct_upper_gap,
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
    return row, {"row": row, "mesh": mesh, "result": result}


def direct_neighbor_gaps(eigenvalues: np.ndarray, local_band: int) -> tuple[float, float]:
    lower = np.nan
    upper = np.nan
    if local_band > 0:
        lower = float(np.min(eigenvalues[:, :, local_band] - eigenvalues[:, :, local_band - 1]))
    if local_band + 1 < eigenvalues.shape[-1]:
        upper = float(np.min(eigenvalues[:, :, local_band + 1] - eigenvalues[:, :, local_band]))
    return lower, upper


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(path: Path, rows: list[dict[str, object]], card_data: dict[str, dict[str, object]]) -> None:
    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "exact spin-up QWZ top candidate validation"
        handle.create_dataset("rows/tag", data=np.array([row["tag"] for row in rows], dtype=object), dtype=string_dtype)
        for column in CSV_COLUMNS:
            if column == "tag":
                continue
            dtype = int if column in ("aM", "Nk", "band", "dimension", "chern_rounded") else float
            handle.create_dataset(f"rows/{column}", data=np.array([row[column] for row in rows], dtype=dtype))
        group = handle.create_group("largest_nk_candidate_grids")
        for tag, data in card_data.items():
            result = data["result"]
            candidate_group = group.create_group(tag)
            for column in CSV_COLUMNS:
                candidate_group.attrs[column] = data["row"][column]
            candidate_group.create_dataset("berry_curvature", data=result["berry_curvature"])
            candidate_group.create_dataset("metric_trace", data=result["metric_trace"])
            candidate_group.create_dataset("ideal_violation", data=result["ideal_violation"])


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    largest_nk = max(int(row["Nk"]) for row in rows)
    final_rows = [row for row in rows if int(row["Nk"]) == largest_nk]
    lines = [
        "Exact spin-up QWZ top candidate validation.\n\n",
        f"largest Nk: {largest_nk}\n\n",
    ]
    for title, key, reverse in [
        ("ranking by Delta/W", "flatness", True),
        ("ranking by relOmega", "berry_relative_std", False),
        ("ranking by mean_T/abs_mean_Omega", "mean_T_over_abs_mean_omega", False),
        ("ranking by score_strict", "score_strict", True),
        ("ranking by score_geometry_first", "score_geometry_first", True),
    ]:
        lines.append(f"[{title}]\n")
        for row in sorted(final_rows, key=lambda item: float(item[key]), reverse=reverse):
            lines.append(summary_line(row))
        lines.append("\n")
    lines.append("[convergence]\n")
    for tag in sorted({str(row["tag"]) for row in rows}):
        selected = sorted([row for row in rows if str(row["tag"]) == tag], key=lambda item: int(item["Nk"]))
        first = selected[0]
        last = selected[-1]
        lines.append(
            f"{tag}: Nk {first['Nk']} -> {last['Nk']}, "
            f"Delta/W {float(first['flatness']):.6e} -> {float(last['flatness']):.6e}, "
            f"relOmega {float(first['berry_relative_std']):.6e} -> {float(last['berry_relative_std']):.6e}, "
            f"meanTnorm {float(first['mean_T_over_abs_mean_omega']):.6e} -> {float(last['mean_T_over_abs_mean_omega']):.6e}, "
            f"score_strict {float(first['score_strict']):.6e} -> {float(last['score_strict']):.6e}\n"
        )
    path.write_text("".join(lines), encoding="ascii")


def summary_line(row: dict[str, object]) -> str:
    return (
        f"{row['tag']} C={int(row['chern_rounded']):+d} "
        f"Delta/W={float(row['flatness']):.6e} relOmega={float(row['berry_relative_std']):.6e} "
        f"meanTnorm={float(row['mean_T_over_abs_mean_omega']):.6e} "
        f"strict={float(row['score_strict']):.6e} geom_first={float(row['score_geometry_first']):.6e}\n"
    )


def make_candidate_card(figure_dir: Path, tag: str, data: dict[str, object], *, output_prefix: str = DEFAULT_OUTPUT_PREFIX) -> list[Path]:
    row = data["row"]
    result = data["result"]
    fig = plt.figure(figsize=(12.0, 8.0), constrained_layout=True)
    axes = fig.subplot_mosaic([["band", "berry", "hist"], ["metric", "ideal", "text"]])
    plot_band_panel(axes["band"], row)
    heatmap_panel(axes["berry"], result["berry_curvature"], "Berry curvature", cmap="RdBu_r", symmetric=True)
    axes["hist"].hist(result["berry_curvature"].ravel(), bins=36, color="0.25", edgecolor="white", linewidth=0.4)
    axes["hist"].axvline(float(row["berry_mean"]), color="tab:red", lw=1.4)
    axes["hist"].set_title("Berry histogram")
    heatmap_panel(axes["metric"], result["metric_trace"], "Tr g")
    heatmap_panel(axes["ideal"], result["ideal_violation"], "Tr g - |Omega|", cmap="magma")
    axes["text"].axis("off")
    axes["text"].text(0.0, 1.0, card_text(row), va="top", ha="left", family="monospace", fontsize=10)
    name = f"candidate_card_{tag}" if output_prefix == DEFAULT_OUTPUT_PREFIX else f"{output_prefix}_candidate_card_{tag}"
    paths = [figure_dir / f"{name}.pdf", figure_dir / f"{name}.png"]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def plot_band_panel(ax: plt.Axes, row: dict[str, object]) -> None:
    mass = float(row["m"])
    a_m = int(row["aM"])
    v0 = float(row["V0"])
    band = int(row["band"])
    dim = int(row["dimension"])
    lower = max(0, band - 2)
    upper = min(dim - 1, band + 2)
    momenta, distances, ticks = square_mbz_path(float(a_m), points_per_segment=50)
    values = np.empty((len(momenta), upper - lower + 1), dtype=float)
    for index, (kx, ky) in enumerate(momenta):
        values[index] = scipy.linalg.eigvalsh(
            spin_up_qwz_supercell_hamiltonian(kx, ky, mass, a_m, v0),
            subset_by_index=(lower, upper),
        )
    for local in range(values.shape[1]):
        global_band = lower + local
        ax.plot(distances, values[:, local], color="tab:red" if global_band == band else "0.35", lw=2.0 if global_band == band else 0.8)
    ax.set_xlim(distances[0], distances[-1])
    ax.set_xticks([distances[tick] for tick in ticks])
    ax.set_xticklabels(["G", "X", "M", "G"])
    ax.set_title("Highlighted band")
    ax.set_ylabel("Energy")
    ax.grid(alpha=0.25)


def heatmap_panel(ax: plt.Axes, grid: np.ndarray, title: str, *, cmap: str = "viridis", symmetric: bool = False) -> None:
    kwargs = {}
    if symmetric:
        vmax = max(float(np.max(np.abs(grid))), 1e-15)
        kwargs = {"vmin": -vmax, "vmax": vmax}
    image = ax.imshow(grid.T, origin="lower", interpolation="nearest", cmap=cmap, **kwargs)
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


def card_text(row: dict[str, object]) -> str:
    return "\n".join(
        [
            str(row["tag"]),
            f"Nk = {int(row['Nk'])}",
            f"C = {float(row['chern']):+.12f}",
            f"W = {float(row['bandwidth']):.6e}",
            f"Delta = {float(row['gap']):.6e}",
            f"Delta/W = {float(row['flatness']):.6e}",
            f"relOmega = {float(row['berry_relative_std']):.6e}",
            f"meanT/|Omega| = {float(row['mean_T_over_abs_mean_omega']):.6e}",
            f"maxT/|Omega| = {float(row['max_T_over_abs_mean_omega']):.6e}",
            f"score_strict = {float(row['score_strict']):.6e}",
        ]
    )


def make_convergence_plots(figure_dir: Path, rows: list[dict[str, object]], *, output_prefix: str = DEFAULT_OUTPUT_PREFIX) -> list[Path]:
    specs = [
        ("flatness", "Delta/W", "flatness_convergence"),
        ("berry_relative_std", "relOmega", "relOmega_convergence"),
        ("mean_T_over_abs_mean_omega", "mean_T/abs_mean_Omega", "meanTnorm_convergence"),
        ("score_strict", "score_strict", "score_convergence"),
    ]
    paths: list[Path] = []
    tags = sorted({str(row["tag"]) for row in rows})
    for key, ylabel, suffix in specs:
        fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
        for tag in tags:
            selected = sorted([row for row in rows if str(row["tag"]) == tag], key=lambda row: int(row["Nk"]))
            ax.plot([int(row["Nk"]) for row in selected], [float(row[key]) for row in selected], marker="o", lw=1.4, label=tag)
        ax.set_xlabel("Nk")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=6)
        name = f"qwz_supercell_top_candidates_{suffix}" if output_prefix == DEFAULT_OUTPUT_PREFIX else f"{output_prefix}_{suffix}"
        for path in [figure_dir / f"{name}.pdf", figure_dir / f"{name}.png"]:
            fig.savefig(path, dpi=200)
            paths.append(path)
        plt.close(fig)
    return paths


def make_figures(figure_dir: Path, rows: list[dict[str, object]], card_data: dict[str, dict[str, object]], *, output_prefix: str) -> list[Path]:
    paths: list[Path] = []
    for tag, data in card_data.items():
        paths.extend(make_candidate_card(figure_dir, tag, data, output_prefix=output_prefix))
    paths.extend(make_convergence_plots(figure_dir, rows, output_prefix=output_prefix))
    return paths


def main() -> None:
    args = parse_args()
    nk_values = parse_int_list(args.nk_values)
    paths = output_paths(args.output_prefix)
    candidates = load_candidates(args.candidates_file)
    rows, card_data = run_validation(candidates, nk_values)
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows, card_data)
    write_summary(paths["summary"], rows)
    figure_paths = make_figures(paths["figure_dir"], rows, card_data, output_prefix=args.output_prefix)
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['summary']}")
    for path in figure_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
