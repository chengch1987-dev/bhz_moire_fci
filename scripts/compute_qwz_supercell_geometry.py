"""Compute geometry diagnostics for selected exact spin-up QWZ supercell bands."""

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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhzmoire.plane_wave import square_mbz_path  # noqa: E402
from bhzmoire.supercell import (  # noqa: E402
    spin_up_qwz_supercell_dimension,
    spin_up_qwz_supercell_hamiltonian,
)
from bhzmoire.supercell_geometry import supercell_band_geometry  # noqa: E402
from bhzmoire.supercell_topology import compute_supercell_eigenvectors  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUTPUT_PREFIX = "qwz_supercell_geometry_candidates"
DEFAULT_CANDIDATES = [
    {"m": -1.0, "aM": 10, "V0": 0.4, "band": 33},
    {"m": -1.0, "aM": 8, "V0": 0.8, "band": 22},
    {"m": -1.5, "aM": 6, "V0": 0.8, "band": 24},
    {"m": -0.5, "aM": 6, "V0": 0.4, "band": 7},
    {"m": -1.5, "aM": 10, "V0": 0.8, "band": 31},
    {"m": -1.0, "aM": 6, "V0": 0.4, "band": 24},
    {"m": -1.5, "aM": 12, "V0": 0.8, "band": 36},
    {"m": -1.0, "aM": 8, "V0": 0.8, "band": 13},
    {"m": -1.0, "aM": 10, "V0": 0.8, "band": 22},
    {"m": -1.0, "aM": 10, "V0": 0.8, "band": 23},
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
    "bandwidth",
    "gap",
    "flatness",
    "direct_lower_gap",
    "direct_upper_gap",
    "berry_mean",
    "berry_std",
    "berry_relative_std",
    "berry_min",
    "berry_max",
    "metric_trace_mean",
    "ideal_violation_mean",
    "ideal_violation_max",
    "ideal_violation_fraction_below_tol",
    "mean_T_over_abs_mean_omega",
    "max_T_over_abs_mean_omega",
    "mean_trace_g_over_abs_mean_omega",
    "quality",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk", type=int, default=21)
    parser.add_argument("--candidates-file", type=Path)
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


def load_candidates(path: Path | None) -> list[dict[str, float | int]]:
    if path is None:
        return [candidate.copy() for candidate in DEFAULT_CANDIDATES]
    with path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append({"m": float(row["m"]), "aM": int(row["aM"]), "V0": float(row["V0"]), "band": int(row["band"])})
    if not rows:
        raise ValueError(f"No candidates found in {path}.")
    return rows


def format_number(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def candidate_tag(candidate: dict[str, float | int]) -> str:
    return (
        f"m{format_number(float(candidate['m']))}_"
        f"aM{int(candidate['aM'])}_"
        f"V0{format_number(float(candidate['V0']))}_"
        f"band{int(candidate['band'])}"
    )


def run_candidates(
    candidates: list[dict[str, float | int]],
    nk: int,
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    rows: list[dict[str, object]] = []
    data: dict[str, dict[str, object]] = {}
    for index, candidate in enumerate(candidates, start=1):
        tag = candidate_tag(candidate)
        mass = float(candidate["m"])
        a_m = int(candidate["aM"])
        v0 = float(candidate["V0"])
        band = int(candidate["band"])
        print(f"[{index}/{len(candidates)}] {tag}: Nk={nk}", flush=True)
        mesh = compute_supercell_eigenvectors(mass, a_m, v0, nk, band=band, bands_around=1)
        result = supercell_band_geometry(mesh, a_m)
        direct_lower_gap, direct_upper_gap = direct_neighbor_gaps(mesh.eigenvalues, band - mesh.band_offset)
        row = {
            "tag": tag,
            "m": mass,
            "aM": a_m,
            "V0": v0,
            "Nk": nk,
            "band": band,
            "dimension": spin_up_qwz_supercell_dimension(a_m),
            "chern": float(result["chern"]),
            "bandwidth": float(result["bandwidth"]),
            "gap": float(result["gap"]),
            "flatness": float(result["flatness"]),
            "direct_lower_gap": direct_lower_gap,
            "direct_upper_gap": direct_upper_gap,
            "berry_mean": float(result["berry_mean"]),
            "berry_std": float(result["berry_std"]),
            "berry_relative_std": float(result["berry_relative_std"]),
            "berry_min": float(result["berry_min"]),
            "berry_max": float(result["berry_max"]),
            "metric_trace_mean": float(result["metric_trace_mean"]),
            "ideal_violation_mean": float(result["ideal_violation_mean"]),
            "ideal_violation_max": float(result["ideal_violation_max"]),
            "ideal_violation_fraction_below_tol": float(result["ideal_violation_fraction_below_tol"]),
            "mean_T_over_abs_mean_omega": float(result["mean_T_over_abs_mean_omega"]),
            "max_T_over_abs_mean_omega": float(result["max_T_over_abs_mean_omega"]),
            "mean_trace_g_over_abs_mean_omega": float(result["mean_trace_g_over_abs_mean_omega"]),
            "quality": str(result["quality"]),
        }
        rows.append(row)
        data[tag] = {"mesh": mesh, "result": result, "row": row}
    return rows, data


def direct_neighbor_gaps(eigenvalues: np.ndarray, local_band: int) -> tuple[float, float]:
    direct_lower_gap = np.nan
    direct_upper_gap = np.nan
    if local_band > 0:
        direct_lower_gap = float(np.min(eigenvalues[:, :, local_band] - eigenvalues[:, :, local_band - 1]))
    if local_band + 1 < eigenvalues.shape[-1]:
        direct_upper_gap = float(np.min(eigenvalues[:, :, local_band + 1] - eigenvalues[:, :, local_band]))
    return direct_lower_gap, direct_upper_gap


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(path: Path, rows: list[dict[str, object]], data: dict[str, dict[str, object]]) -> None:
    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "exact spin-up QWZ supercell geometry diagnostics"
        handle.create_dataset("rows/tag", data=np.array([row["tag"] for row in rows], dtype=object), dtype=string_dtype)
        handle.create_dataset("rows/quality", data=np.array([row["quality"] for row in rows], dtype=object), dtype=string_dtype)
        for column in CSV_COLUMNS:
            if column in ("tag", "quality"):
                continue
            dtype = int if column in ("aM", "Nk", "band", "dimension") else float
            handle.create_dataset(f"rows/{column}", data=np.array([row[column] for row in rows], dtype=dtype))

        group = handle.create_group("candidates")
        for row in rows:
            tag = str(row["tag"])
            result = data[tag]["result"]
            mesh = data[tag]["mesh"]
            candidate_group = group.create_group(tag)
            for column in CSV_COLUMNS:
                candidate_group.attrs[column] = row[column]
            candidate_group.create_dataset("momenta", data=mesh.momenta)
            candidate_group.create_dataset("eigenvalues", data=mesh.eigenvalues)
            candidate_group.create_dataset("berry_curvature", data=result["berry_curvature"])
            candidate_group.create_dataset("berry_phase", data=result["berry_phase"])
            candidate_group.create_dataset("metric_trace", data=result["metric_trace"])
            candidate_group.create_dataset("metric_xx", data=result["metric_xx"])
            candidate_group.create_dataset("metric_yy", data=result["metric_yy"])
            candidate_group.create_dataset("ideal_violation", data=result["ideal_violation"])


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "Exact spin-up QWZ supercell geometry diagnostics.\n",
        "Berry curvature uses sewn FHS plaquette phases divided by reduced-BZ plaquette area.\n",
        "Quantum metric uses gauge-invariant projector-distance finite differences with sewn boundaries.\n\n",
    ]
    for row in rows:
        lines.append(
            f"{row['tag']}: C={float(row['chern']):+.12f}, "
            f"W={float(row['bandwidth']):.6e}, Delta={float(row['gap']):.6e}, "
            f"Delta/W={float(row['flatness']):.6e}, "
            f"berry_rel_std={float(row['berry_relative_std']):.6e}, "
            f"mean_Tr_g={float(row['metric_trace_mean']):.6e}, "
            f"mean_T={float(row['ideal_violation_mean']):.6e}, "
            f"max_T={float(row['ideal_violation_max']):.6e}, "
            f"mean_T/abs_mean_Omega={float(row['mean_T_over_abs_mean_omega']):.6e}, "
            f"max_T/abs_mean_Omega={float(row['max_T_over_abs_mean_omega']):.6e}, "
            f"quality={row['quality']}\n"
        )
    path.write_text("".join(lines), encoding="ascii")


def make_figures(figure_dir: Path, output_prefix: str, rows: list[dict[str, object]], data: dict[str, dict[str, object]]) -> list[Path]:
    paths: list[Path] = []
    for row in rows:
        tag = str(row["tag"])
        result = data[tag]["result"]
        paths.extend(plot_heatmap(figure_dir, figure_name(output_prefix, tag, "berry"), result["berry_curvature"], "Berry curvature", cmap="RdBu_r", symmetric=True))
        paths.extend(plot_heatmap(figure_dir, figure_name(output_prefix, tag, "metric_trace"), result["metric_trace"], "Tr g"))
        paths.extend(plot_heatmap(figure_dir, figure_name(output_prefix, tag, "ideal_violation"), result["ideal_violation"], "Tr g - |Omega|", cmap="magma"))
        paths.extend(plot_band_path(figure_dir, figure_name(output_prefix, tag, "bands"), row))
        paths.extend(plot_berry_histogram(figure_dir, figure_name(output_prefix, tag, "berry_hist"), result["berry_curvature"], row))
    return paths


def figure_name(output_prefix: str, tag: str, kind: str) -> str:
    base = f"geometry_candidate_{tag}_{kind}"
    return base if output_prefix == DEFAULT_OUTPUT_PREFIX else f"{output_prefix}_{base}"


def plot_heatmap(
    figure_dir: Path,
    name: str,
    grid: np.ndarray,
    label: str,
    *,
    cmap: str = "viridis",
    symmetric: bool = False,
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(4.8, 4.1), constrained_layout=True)
    kwargs = {}
    if symmetric:
        vmax = max(float(np.max(np.abs(grid))), 1e-15)
        kwargs = {"vmin": -vmax, "vmax": vmax}
    image = ax.imshow(grid.T, origin="lower", interpolation="nearest", cmap=cmap, **kwargs)
    ax.set_xlabel("kx mesh index")
    ax.set_ylabel("ky mesh index")
    ax.set_title(label)
    fig.colorbar(image, ax=ax, label=label)
    return save_figure(fig, figure_dir, name)


def plot_berry_histogram(figure_dir: Path, name: str, berry_curvature: np.ndarray, row: dict[str, object]) -> list[Path]:
    fig, ax = plt.subplots(figsize=(4.8, 3.5), constrained_layout=True)
    ax.hist(berry_curvature.ravel(), bins=32, color="0.25", edgecolor="white", linewidth=0.5)
    ax.axvline(float(row["berry_mean"]), color="tab:red", lw=1.5)
    ax.set_xlabel("Berry curvature")
    ax.set_ylabel("count")
    ax.set_title(str(row["tag"]))
    return save_figure(fig, figure_dir, name)


def plot_band_path(figure_dir: Path, name: str, row: dict[str, object]) -> list[Path]:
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

    fig, ax = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
    for local in range(values.shape[1]):
        global_band = lower + local
        ax.plot(
            distances,
            values[:, local],
            color="tab:red" if global_band == band else "0.35",
            lw=2.0 if global_band == band else 0.8,
            zorder=3 if global_band == band else 1,
        )
    ax.set_xlim(distances[0], distances[-1])
    ax.set_ylabel("Energy")
    ax.set_xticks([distances[tick] for tick in ticks])
    ax.set_xticklabels(["Gamma", "X", "M", "Gamma"])
    ax.set_title(str(row["tag"]))
    ax.grid(alpha=0.25)
    return save_figure(fig, figure_dir, name)


def save_figure(fig: plt.Figure, figure_dir: Path, name: str) -> list[Path]:
    paths = [figure_dir / f"{name}.pdf", figure_dir / f"{name}.png"]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def main() -> None:
    args = parse_args()
    paths = output_paths(args.output_prefix)
    candidates = load_candidates(args.candidates_file)
    rows, data = run_candidates(candidates, args.nk)
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows, data)
    write_summary(paths["summary"], rows)
    figure_paths = make_figures(paths["figure_dir"], args.output_prefix, rows, data)
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['summary']}")
    for path in figure_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
