"""Scan exact spin-up QWZ supercell minibands for isolated Chern flat bands."""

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

from bhzmoire.plane_wave import square_mbz_path, uniform_mbz_mesh  # noqa: E402
from bhzmoire.supercell import (  # noqa: E402
    spin_up_qwz_supercell_dimension,
    spin_up_qwz_supercell_hamiltonian,
)
from bhzmoire.supercell_topology import (  # noqa: E402
    fhs_chern_from_vectors,
    supercell_band_chern,
    supercell_sewing_matrices,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUTPUT_PREFIX = "qwz_supercell_chern_flatness_scan"
DEFAULT_M_VALUES = [-1.5, -1.0, -0.5]
DEFAULT_AM_VALUES = [6, 8, 10, 12, 16]
DEFAULT_V0_VALUES = [0.1, 0.2, 0.4, 0.8]
QUICK_CONFIG = {"m_values": [-1.0], "a_m_values": [6], "v0_values": [0.4], "nk": 9, "max_bands": 12}
CHERN_INTEGER_TOL = 1e-6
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
    "lower_gap",
    "upper_gap",
    "isolated",
    "chern_integer",
    "candidate",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m-values", default=",".join(map(str, DEFAULT_M_VALUES)))
    parser.add_argument("--aM-values", default=",".join(map(str, DEFAULT_AM_VALUES)))
    parser.add_argument("--v0-values", default=",".join(map(str, DEFAULT_V0_VALUES)))
    parser.add_argument("--nk", type=int, default=15)
    parser.add_argument("--max-bands", type=int, default=40)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> dict[str, object]:
    if args.quick:
        return {"output_prefix": args.output_prefix, **QUICK_CONFIG}
    return {
        "m_values": parse_float_list(args.m_values),
        "a_m_values": parse_int_list(args.aM_values),
        "v0_values": parse_float_list(args.v0_values),
        "nk": args.nk,
        "max_bands": args.max_bands,
        "output_prefix": args.output_prefix,
    }


def parse_float_list(text: str) -> list[float]:
    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("Expected at least one float value.")
    return [float(value) for value in values]


def parse_int_list(text: str) -> list[int]:
    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("Expected at least one integer value.")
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


def parameter_tag(mass: float, a_m: int, v0: float) -> str:
    return f"m{format_number(mass)}_aM{a_m}_V0{format_number(v0)}"


def candidate_tag(row: dict[str, object]) -> str:
    return f"{row['tag']}_band{int(row['band'])}"


def format_number(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def scan_all(
    m_values: list[float],
    a_m_values: list[int],
    v0_values: list[float],
    nk: int,
    max_bands: int,
    *,
    paths: dict[str, Path] | None = None,
    progress: bool = True,
) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    """Run the topology scan and return rows plus candidate curvature grids."""

    rows: list[dict[str, object]] = []
    curvature_cache: dict[str, np.ndarray] = {}
    total = len(m_values) * len(a_m_values) * len(v0_values)
    step = 0
    for mass in m_values:
        for a_m in a_m_values:
            for v0 in v0_values:
                step += 1
                if progress:
                    print(
                        f"[{step}/{total}] m={mass:+.4g}, aM={a_m}, V0={v0:g}, "
                        f"Nk={nk}, max_bands={max_bands}",
                        flush=True,
                    )
                point_rows, point_curvatures = scan_parameter_point(mass, a_m, v0, nk, max_bands)
                rows.extend(point_rows)
                curvature_cache.update(point_curvatures)
                if paths is not None:
                    write_csv(paths["csv"], rows)
                    write_hdf5(paths["h5"], rows)
                    write_summary(paths["summary"], rows)
    return rows, curvature_cache


def scan_parameter_point(
    mass: float,
    a_m: int,
    v0: float,
    nk: int,
    max_bands: int,
) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    """Scan low minibands for one parameter point."""

    if nk < 2:
        raise ValueError(f"FHS mesh requires nk >= 2, got {nk}.")
    if max_bands < 1:
        raise ValueError(f"max_bands must be positive, got {max_bands}.")

    dim = spin_up_qwz_supercell_dimension(a_m)
    n_scan = min(max_bands, dim)
    upper = min(dim - 1, n_scan)
    n_selected = upper + 1
    tag = parameter_tag(mass, a_m, v0)
    mesh = uniform_mbz_mesh(nk, float(a_m))
    values = np.empty((nk, nk, n_selected), dtype=float)
    vectors = np.empty((nk, nk, n_selected, dim), dtype=complex)

    for ix in range(nk):
        for iy in range(nk):
            kx, ky = mesh[ix, iy]
            point_values, point_vectors = scipy.linalg.eigh(
                spin_up_qwz_supercell_hamiltonian(kx, ky, mass, a_m, v0),
                subset_by_index=(0, upper),
            )
            values[ix, iy] = point_values
            vectors[ix, iy] = point_vectors.T
    vectors = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)

    sx, sy = supercell_sewing_matrices(a_m)
    rows: list[dict[str, object]] = []
    curvature_cache: dict[str, np.ndarray] = {}
    for band in range(n_scan):
        chern, curvature = safe_chern(vectors[:, :, band, :], sx=sx, sy=sy)
        chern_no_sewing, _ = safe_chern(vectors[:, :, band, :])
        row = band_row(
            tag,
            mass,
            a_m,
            v0,
            nk,
            band,
            dim,
            values,
            chern,
            chern_no_sewing,
        )
        rows.append(row)
        if row["candidate"] and curvature is not None:
            curvature_cache[candidate_tag(row)] = curvature
    return rows, curvature_cache


def safe_chern(
    vectors: np.ndarray,
    *,
    sx: np.ndarray | None = None,
    sy: np.ndarray | None = None,
) -> tuple[float, np.ndarray | None]:
    try:
        return fhs_chern_from_vectors(vectors, sx=sx, sy=sy)
    except ValueError:
        return np.nan, None


def band_row(
    tag: str,
    mass: float,
    a_m: int,
    v0: float,
    nk: int,
    band: int,
    dim: int,
    values: np.ndarray,
    chern: float,
    chern_no_sewing: float,
) -> dict[str, object]:
    flat = values.reshape(-1, values.shape[-1])
    band_min = np.min(flat, axis=0)
    band_max = np.max(flat, axis=0)
    bandwidth = float(band_max[band] - band_min[band])
    lower_gap = np.nan
    upper_gap = np.nan
    direct_lower_gap = np.nan
    direct_upper_gap = np.nan
    if band > 0:
        lower_gap = float(band_min[band] - band_max[band - 1])
        direct_lower_gap = float(np.min(values[:, :, band] - values[:, :, band - 1]))
    if band + 1 < values.shape[-1]:
        upper_gap = float(band_min[band + 1] - band_max[band])
        direct_upper_gap = float(np.min(values[:, :, band + 1] - values[:, :, band]))
    gap = float(np.nanmin([lower_gap, upper_gap]))
    flatness = gap / bandwidth if bandwidth > 0.0 else np.nan
    chern_rounded = int(np.rint(chern)) if np.isfinite(chern) else 0
    chern_integer = bool(np.isfinite(chern) and abs(chern - chern_rounded) <= CHERN_INTEGER_TOL)
    isolated = bool(gap > 0.0)
    candidate = bool(isolated and chern_integer and abs(chern_rounded) == 1)
    return {
        "tag": tag,
        "m": float(mass),
        "aM": int(a_m),
        "V0": float(v0),
        "Nk": int(nk),
        "band": int(band),
        "dimension": int(dim),
        "chern": float(chern),
        "chern_rounded": int(chern_rounded),
        "chern_no_sewing": float(chern_no_sewing),
        "bandwidth": bandwidth,
        "gap": gap,
        "flatness": float(flatness),
        "direct_lower_gap": direct_lower_gap,
        "direct_upper_gap": direct_upper_gap,
        "lower_gap": lower_gap,
        "upper_gap": upper_gap,
        "isolated": isolated,
        "chern_integer": chern_integer,
        "candidate": candidate,
    }


def isolated_chern_candidates(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [row for row in rows if is_isolated_chern_candidate(row)]


def is_isolated_chern_candidate(row: dict[str, object]) -> bool:
    if "candidate" in row:
        return bool(row["candidate"])
    return (
        bool(row["isolated"])
        and bool(row["chern_integer"])
        and abs(int(row["chern_rounded"])) == 1
    )


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(path: Path, rows: list[dict[str, object]]) -> None:
    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "exact spin-up QWZ supercell Chern flatness scan"
        handle.create_dataset("rows/tag", data=np.array([row["tag"] for row in rows], dtype=object), dtype=string_dtype)
        for column in CSV_COLUMNS:
            if column == "tag":
                continue
            if column in ("aM", "Nk", "band", "dimension", "chern_rounded"):
                dtype = int
            elif column in ("isolated", "chern_integer", "candidate"):
                dtype = bool
            else:
                dtype = float
            handle.create_dataset(f"rows/{column}", data=np.array([row[column] for row in rows], dtype=dtype))


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    candidates = isolated_chern_candidates(rows)
    isolated_c0 = [
        row
        for row in rows
        if bool(row["isolated"]) and bool(row["chern_integer"]) and int(row["chern_rounded"]) == 0
    ]
    nonisolated_c1 = [
        row
        for row in rows
        if (not bool(row["isolated"])) and bool(row["chern_integer"]) and abs(int(row["chern_rounded"])) == 1
    ]
    lines = [
        "Exact spin-up QWZ supercell Chern-flatness scan.\n",
        "FHS Chern numbers use reduced-zone boundary sewing. No-sewing Chern is diagnostic only.\n\n",
        f"isolated C=0 bands: {len(isolated_c0)}\n",
        f"isolated C=+/-1 bands: {len(candidates)}\n",
        f"non-isolated C=+/-1 bands: {len(nonisolated_c1)}\n\n",
    ]
    lines.extend(summary_block("All isolated C=+/-1 sorted by Delta/W", sorted(candidates, key=lambda row: float(row["flatness"]), reverse=True)))
    lines.extend(summary_block("Top 20 isolated C=+/-1 sorted by Delta", sorted(candidates, key=lambda row: float(row["gap"]), reverse=True)[:20]))
    lines.extend(summary_block("Top 20 isolated C=+/-1 sorted by smallest W", sorted(candidates, key=lambda row: float(row["bandwidth"]))[:20]))
    lines.append("[sum of Chern numbers over scanned bands]\n")
    for key in sorted({str(row["tag"]) for row in rows}):
        selected = [row for row in rows if str(row["tag"]) == key and np.isfinite(float(row["chern"]))]
        total = sum(float(row["chern"]) for row in selected)
        rounded_total = sum(int(row["chern_rounded"]) for row in selected if bool(row["chern_integer"]))
        lines.append(f"{key}: raw_sum={total:+.12f}, integer_sum={rounded_total:+d}, bands={len(selected)}\n")
    path.write_text("".join(lines), encoding="ascii")


def summary_block(title: str, rows: list[dict[str, object]]) -> list[str]:
    lines = [f"[{title}]\n"]
    if not rows:
        lines.append("none\n\n")
        return lines
    for row in rows:
        lines.append(
            f"{candidate_tag(row)} C={int(row['chern_rounded']):+d} "
            f"W={float(row['bandwidth']):.6e} Delta={float(row['gap']):.6e} "
            f"Delta/W={float(row['flatness']):.6e} "
            f"no_sewing={float(row['chern_no_sewing']):+.6f}\n"
        )
    lines.append("\n")
    return lines


def make_figures(
    figure_dir: Path,
    output_prefix: str,
    rows: list[dict[str, object]],
    curvature_cache: dict[str, np.ndarray],
) -> list[Path]:
    paths: list[Path] = []
    masses = sorted({float(row["m"]) for row in rows})
    for mass in masses:
        paths.extend(plot_best_flatness_heatmap(figure_dir, output_prefix, rows, mass))
        paths.extend(plot_num_chern_heatmap(figure_dir, output_prefix, rows, mass))
    for tag in sorted({str(row["tag"]) for row in rows if bool(row["candidate"])}):
        paths.extend(plot_scatter(figure_dir, output_prefix, [row for row in rows if str(row["tag"]) == tag], tag))
    top_candidates = sorted(isolated_chern_candidates(rows), key=lambda row: float(row["flatness"]), reverse=True)[:5]
    for row in top_candidates:
        key = candidate_tag(row)
        curvature = curvature_cache.get(key)
        if curvature is None:
            result = supercell_band_chern(
                float(row["m"]),
                int(row["aM"]),
                float(row["V0"]),
                int(row["Nk"]),
                band=int(row["band"]),
                bands_around=1,
            )
            curvature = np.asarray(result["curvature"], dtype=float)
        paths.extend(plot_berry_curvature(figure_dir, f"{output_prefix}_berry_top_{key}", row, curvature))
        paths.extend(plot_band_path(figure_dir, f"{output_prefix}_bands_top_{key}", row))
    return paths


def plot_best_flatness_heatmap(
    figure_dir: Path,
    output_prefix: str,
    rows: list[dict[str, object]],
    mass: float,
) -> list[Path]:
    a_values = sorted({int(row["aM"]) for row in rows if float(row["m"]) == mass})
    v_values = sorted({float(row["V0"]) for row in rows if float(row["m"]) == mass})
    grid = np.full((len(a_values), len(v_values)), np.nan, dtype=float)
    for ia, a_m in enumerate(a_values):
        for iv, v0 in enumerate(v_values):
            selected = [
                row
                for row in rows
                if float(row["m"]) == mass and int(row["aM"]) == a_m and np.isclose(float(row["V0"]), v0) and bool(row["candidate"])
            ]
            if selected:
                grid[ia, iv] = max(float(row["flatness"]) for row in selected)
    return heatmap(
        figure_dir,
        f"qwz_supercell_best_chern_flatness_m_{format_number(mass)}" if output_prefix == DEFAULT_OUTPUT_PREFIX else f"{output_prefix}_best_chern_flatness_m_{format_number(mass)}",
        grid,
        a_values,
        v_values,
        "best isolated C=+/-1 Delta/W",
    )


def plot_num_chern_heatmap(
    figure_dir: Path,
    output_prefix: str,
    rows: list[dict[str, object]],
    mass: float,
) -> list[Path]:
    a_values = sorted({int(row["aM"]) for row in rows if float(row["m"]) == mass})
    v_values = sorted({float(row["V0"]) for row in rows if float(row["m"]) == mass})
    grid = np.zeros((len(a_values), len(v_values)), dtype=float)
    for ia, a_m in enumerate(a_values):
        for iv, v0 in enumerate(v_values):
            grid[ia, iv] = sum(
                1
                for row in rows
                if float(row["m"]) == mass and int(row["aM"]) == a_m and np.isclose(float(row["V0"]), v0) and bool(row["candidate"])
            )
    return heatmap(
        figure_dir,
        f"qwz_supercell_num_chern_bands_m_{format_number(mass)}" if output_prefix == DEFAULT_OUTPUT_PREFIX else f"{output_prefix}_num_chern_bands_m_{format_number(mass)}",
        grid,
        a_values,
        v_values,
        "number of isolated C=+/-1 bands",
    )


def heatmap(
    figure_dir: Path,
    name: str,
    grid: np.ndarray,
    a_values: list[int],
    v_values: list[float],
    colorbar_label: str,
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(5.0, 3.8), constrained_layout=True)
    image = ax.imshow(grid.T, origin="lower", aspect="auto", interpolation="nearest")
    ax.set_xticks(np.arange(len(a_values)))
    ax.set_xticklabels([str(value) for value in a_values])
    ax.set_yticks(np.arange(len(v_values)))
    ax.set_yticklabels([f"{value:g}" for value in v_values])
    ax.set_xlabel("aM")
    ax.set_ylabel("V0")
    fig.colorbar(image, ax=ax, label=colorbar_label)
    return save_figure(fig, figure_dir, name)


def plot_scatter(
    figure_dir: Path,
    output_prefix: str,
    rows: list[dict[str, object]],
    tag: str,
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(5.4, 3.7), constrained_layout=True)
    cherns = np.array([int(row["chern_rounded"]) if bool(row["chern_integer"]) else 99 for row in rows])
    colors = np.where(cherns == 1, "tab:red", np.where(cherns == -1, "tab:blue", np.where(cherns == 0, "0.55", "tab:orange")))
    ax.scatter([int(row["band"]) for row in rows], [float(row["flatness"]) for row in rows], c=colors, s=24)
    ax.set_xlabel("band")
    ax.set_ylabel("Delta/W")
    if any(float(row["flatness"]) > 0.0 for row in rows):
        ax.set_yscale("symlog", linthresh=1.0)
    ax.set_title(tag)
    ax.grid(alpha=0.25)
    name = f"qwz_supercell_chern_scatter_{tag}" if output_prefix == DEFAULT_OUTPUT_PREFIX else f"{output_prefix}_chern_scatter_{tag}"
    return save_figure(fig, figure_dir, name)


def plot_berry_curvature(
    figure_dir: Path,
    name: str,
    row: dict[str, object],
    curvature: np.ndarray,
) -> list[Path]:
    fig, ax = plt.subplots(figsize=(4.8, 4.1), constrained_layout=True)
    vmax = max(float(np.max(np.abs(curvature))), 1e-15)
    image = ax.imshow(curvature.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_xlabel("kx mesh index")
    ax.set_ylabel("ky mesh index")
    ax.set_title(f"{candidate_tag(row)}, C={int(row['chern_rounded']):+d}")
    fig.colorbar(image, ax=ax, label="FHS plaquette phase")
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
    ax.set_title(candidate_tag(row))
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
    config = config_from_args(args)
    paths = output_paths(str(config["output_prefix"]))
    rows, curvature_cache = scan_all(
        list(config["m_values"]),
        list(config["a_m_values"]),
        list(config["v0_values"]),
        int(config["nk"]),
        int(config["max_bands"]),
        paths=paths,
        progress=True,
    )
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows)
    write_summary(paths["summary"], rows)
    figure_paths = make_figures(paths["figure_dir"], str(config["output_prefix"]), rows, curvature_cache)
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['summary']}")
    for path in figure_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
