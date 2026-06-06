"""Scan noninteracting square-moire BHZ flatness diagnostics."""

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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhzmoire.bhz import h_bhz, h_up  # noqa: E402
from bhzmoire.plane_wave import (  # noqa: E402
    diagonalize_uniform_mesh,
    max_adjacent_pair_splitting,
    miniband_metrics,
    pair_miniband_metrics,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_M_VALUES = [-1.5, -1.0, -0.5]
DEFAULT_AM_VALUES = [4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0]
DEFAULT_V0_VALUES = [0.05, 0.1, 0.2, 0.4, 0.8, 1.2]
DEFAULT_OUTPUT_PREFIX = "moire_bhz_flatness_scan"
CSV_COLUMNS = [
    "mode",
    "m",
    "aM",
    "V0",
    "cutoff",
    "Nk",
    "index",
    "bandwidth",
    "gap",
    "flatness",
    "isolated",
    "max_pair_splitting",
]


def parse_args() -> argparse.Namespace:
    """Return command-line arguments for the flatness scan."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m-values", default=",".join(map(str, DEFAULT_M_VALUES)))
    parser.add_argument("--aM-values", default=",".join(map(str, DEFAULT_AM_VALUES)))
    parser.add_argument("--v0-values", default=",".join(map(str, DEFAULT_V0_VALUES)))
    parser.add_argument("--cutoff", type=int, default=2)
    parser.add_argument("--nk", type=int, default=15)
    parser.add_argument("--max-bands", type=int, default=12)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--quick", action="store_true", help="Run a tiny smoke-test scan.")
    return parser.parse_args()


def scan_config_from_args(args: argparse.Namespace) -> dict[str, object]:
    """Return concrete scan values, applying quick-mode overrides."""

    if args.quick:
        return {
            "m_values": [-1.0],
            "a_m_values": [8.0],
            "v0_values": [0.2],
            "cutoff": 1,
            "nk": 7,
            "max_bands": 6,
            "output_prefix": args.output_prefix,
        }
    return {
        "m_values": parse_float_list(args.m_values),
        "a_m_values": parse_float_list(args.aM_values),
        "v0_values": parse_float_list(args.v0_values),
        "cutoff": args.cutoff,
        "nk": args.nk,
        "max_bands": args.max_bands,
        "output_prefix": args.output_prefix,
    }


def parse_float_list(text: str) -> list[float]:
    """Parse a comma-separated float list."""

    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("Expected at least one numeric value.")
    return [float(value) for value in values]


def output_paths(output_prefix: str, root: Path = REPO_ROOT) -> dict[str, Path]:
    """Return output paths for scan products."""

    data_dir = root / "data" / "processed"
    figure_dir = root / "figures" / "single_particle"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    return {
        "h5": data_dir / f"{output_prefix}.h5",
        "csv": data_dir / f"{output_prefix}_summary.csv",
        "summary": figure_dir / f"{output_prefix}_top_candidates.txt",
        "figure_dir": figure_dir,
    }


def scan_parameter_grid(
    m_values: list[float],
    a_m_values: list[float],
    v0_values: list[float],
    cutoff: int,
    nk: int,
    max_bands: int,
    *,
    progress: bool = True,
    agreement_atol: float = 1e-10,
) -> tuple[list[dict[str, object]], list[dict[str, float]]]:
    """Run the scan and return long-form rows plus per-point diagnostics."""

    rows: list[dict[str, object]] = []
    points: list[dict[str, float]] = []
    total = len(m_values) * len(a_m_values) * len(v0_values)
    point_number = 0
    for mass in m_values:
        for a_m in a_m_values:
            for v0 in v0_values:
                point_number += 1
                if progress:
                    print(
                        f"[{point_number}/{total}] m={mass:+.4g}, aM={a_m:g}, "
                        f"V0={v0:g}, cutoff={cutoff}, Nk={nk}",
                        flush=True,
                    )
                point_rows, point_diag = compute_scan_point(mass, a_m, v0, cutoff, nk, max_bands)
                rows.extend(point_rows)
                points.append(point_diag)
                if point_diag["metric_disagreement"] > agreement_atol and progress:
                    print(
                        "  warning: spin-up/pair metric disagreement "
                        f"{point_diag['metric_disagreement']:.3e}",
                        flush=True,
                    )
    return rows, points


def compute_scan_point(
    mass: float,
    a_m: float,
    v0: float,
    cutoff: int,
    nk: int,
    max_bands: int,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    """Compute spin-up and full-pair metrics for one parameter point."""

    _, spin_bands = diagonalize_uniform_mesh(
        nk,
        mass,
        a_m,
        cutoff,
        v0,
        internal_hamiltonian=h_up,
        n_internal=2,
    )
    _, full_bands = diagonalize_uniform_mesh(
        nk,
        mass,
        a_m,
        cutoff,
        v0,
        internal_hamiltonian=h_bhz,
        n_internal=4,
    )
    spin_metrics = miniband_metrics(spin_bands)
    pair_metrics = pair_miniband_metrics(full_bands)
    max_splitting = max_adjacent_pair_splitting(full_bands)
    rows = []
    rows.extend(
        metric_rows("spin_up", mass, a_m, v0, cutoff, nk, max_bands, spin_metrics, max_splitting)
    )
    rows.extend(
        metric_rows("full_pair", mass, a_m, v0, cutoff, nk, max_bands, pair_metrics, max_splitting)
    )
    disagreement = metric_disagreement(spin_metrics, pair_metrics, max_bands)
    return rows, {
        "m": mass,
        "aM": a_m,
        "V0": v0,
        "max_pair_splitting": max_splitting,
        "metric_disagreement": disagreement,
    }


def metric_rows(
    mode: str,
    mass: float,
    a_m: float,
    v0: float,
    cutoff: int,
    nk: int,
    max_bands: int,
    metrics: dict[str, np.ndarray],
    max_pair_splitting: float,
) -> list[dict[str, object]]:
    """Return CSV/HDF5 rows for one metric mode."""

    count = min(max_bands, len(metrics["bandwidth"]))
    rows = []
    for index in range(count):
        gap = float(metrics["gap"][index])
        rows.append(
            {
                "mode": mode,
                "m": float(mass),
                "aM": float(a_m),
                "V0": float(v0),
                "cutoff": int(cutoff),
                "Nk": int(nk),
                "index": int(index),
                "bandwidth": float(metrics["bandwidth"][index]),
                "gap": gap,
                "flatness": float(metrics["flatness"][index]),
                "isolated": bool(gap > 0.0),
                "max_pair_splitting": float(max_pair_splitting),
            }
        )
    return rows


def metric_disagreement(
    spin_metrics: dict[str, np.ndarray],
    pair_metrics: dict[str, np.ndarray],
    max_bands: int,
) -> float:
    """Return max absolute disagreement between spin-up and full-pair metrics."""

    count = min(max_bands, len(spin_metrics["bandwidth"]), len(pair_metrics["bandwidth"]))
    differences = []
    for key in ("bandwidth", "gap", "flatness"):
        differences.append(np.nanmax(np.abs(spin_metrics[key][:count] - pair_metrics[key][:count])))
    return float(np.nanmax(differences))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write long-form scan rows to CSV."""

    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(
    path: Path,
    rows: list[dict[str, object]],
    points: list[dict[str, float]],
    config: dict[str, object],
) -> None:
    """Write scan rows and metadata to HDF5."""

    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "square moire BHZ flatness scan"
        handle.attrs["cutoff"] = int(config["cutoff"])
        handle.attrs["Nk"] = int(config["nk"])
        handle.attrs["max_bands"] = int(config["max_bands"])
        handle.attrs["m_values"] = np.array(config["m_values"], dtype=float)
        handle.attrs["aM_values"] = np.array(config["a_m_values"], dtype=float)
        handle.attrs["V0_values"] = np.array(config["v0_values"], dtype=float)
        handle.create_dataset("rows/mode", data=np.array([row["mode"] for row in rows], dtype=object), dtype=string_dtype)
        for column in CSV_COLUMNS[1:]:
            dtype = bool if column == "isolated" else float
            if column in ("cutoff", "Nk", "index"):
                dtype = int
            handle.create_dataset(f"rows/{column}", data=np.array([row[column] for row in rows], dtype=dtype))
        handle.create_dataset(
            "points/max_pair_splitting",
            data=np.array([point["max_pair_splitting"] for point in points], dtype=float),
        )
        handle.create_dataset(
            "points/metric_disagreement",
            data=np.array([point["metric_disagreement"] for point in points], dtype=float),
        )


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    """Write readable top-candidate summary sections."""

    sections = [
        ("Top isolated spin-up candidates by Delta/W", "spin_up", "flatness", True),
        ("Top isolated full-pair candidates by Delta/W", "full_pair", "flatness", True),
        ("Top isolated spin-up candidates by smallest W", "spin_up", "bandwidth", False),
        ("Top isolated full-pair candidates by smallest W", "full_pair", "bandwidth", False),
        ("Top isolated candidates by positive Delta", None, "gap", True),
    ]
    lines: list[str] = []
    for title, mode, key, descending in sections:
        lines.append(f"[{title}]\n")
        candidates = sorted_candidates(rows, mode=mode, key=key, descending=descending)[:20]
        if not candidates:
            lines.append("No isolated candidates.\n\n")
            continue
        for row in candidates:
            lines.append(format_candidate(row) + "\n")
        lines.append("\n")
    path.write_text("".join(lines), encoding="ascii")


def sorted_candidates(
    rows: list[dict[str, object]],
    *,
    mode: str | None,
    key: str,
    descending: bool,
) -> list[dict[str, object]]:
    """Return isolated rows sorted by a requested metric."""

    candidates = [
        row
        for row in rows
        if bool(row["isolated"])
        and np.isfinite(float(row[key]))
        and (mode is None or row["mode"] == mode)
    ]
    return sorted(candidates, key=lambda row: float(row[key]), reverse=descending)


def format_candidate(row: dict[str, object]) -> str:
    """Return one readable candidate line."""

    return (
        f"{row['mode']:9s} m={float(row['m']):+.3g} aM={float(row['aM']):.6g} "
        f"V0={float(row['V0']):.6g} index={int(row['index']):2d} "
        f"W={float(row['bandwidth']):.6e} Delta={float(row['gap']):.6e} "
        f"Delta/W={float(row['flatness']):.6e} "
        f"split={float(row['max_pair_splitting']):.3e}"
    )


def generate_heatmaps(
    figure_dir: Path,
    rows: list[dict[str, object]],
    m_values: list[float],
    a_m_values: list[float],
    v0_values: list[float],
    cutoff: int,
    nk: int,
    max_bands: int,
    output_prefix: str,
) -> None:
    """Generate all requested heatmaps."""

    specs = [
        ("spin_up", "flatness", "max", "best_spin_up_flatness", "best isolated spin-up Delta/W"),
        ("full_pair", "flatness", "max", "best_pair_flatness", "best isolated full-pair Delta/W"),
        ("spin_up", "gap", "max", "best_spin_up_gap", "best isolated spin-up Delta"),
        ("full_pair", "gap", "max", "best_pair_gap", "best isolated full-pair Delta"),
        ("spin_up", "bandwidth", "min", "min_spin_up_bandwidth", "smallest isolated spin-up W"),
        ("full_pair", "bandwidth", "min", "min_pair_bandwidth", "smallest isolated full-pair W"),
    ]
    for mass in m_values:
        for mode, metric, reducer, suffix, label in specs:
            grid = heatmap_grid(rows, mass, mode, metric, reducer, a_m_values, v0_values)
            filename = heatmap_filename(output_prefix, suffix, mass)
            save_heatmap(
                figure_dir,
                filename,
                grid,
                a_m_values,
                v0_values,
                title=f"{label}, m={mass:g}",
                subtitle=f"cutoff={cutoff}, Nk={nk}, max_bands={max_bands}",
                colorbar_label=label,
            )


def heatmap_grid(
    rows: list[dict[str, object]],
    mass: float,
    mode: str,
    metric: str,
    reducer: str,
    a_m_values: list[float],
    v0_values: list[float],
) -> np.ndarray:
    """Return an ``(len(V0), len(aM))`` heatmap grid for isolated candidates."""

    grid = np.full((len(v0_values), len(a_m_values)), np.nan, dtype=float)
    for ia, a_m in enumerate(a_m_values):
        for iv, v0 in enumerate(v0_values):
            values = [
                float(row[metric])
                for row in rows
                if row["mode"] == mode
                and bool(row["isolated"])
                and np.isclose(float(row["m"]), mass)
                and np.isclose(float(row["aM"]), a_m)
                and np.isclose(float(row["V0"]), v0)
                and np.isfinite(float(row[metric]))
            ]
            if values:
                grid[iv, ia] = max(values) if reducer == "max" else min(values)
    return grid


def heatmap_filename(output_prefix: str, suffix: str, mass: float) -> str:
    """Return the base filename for one heatmap."""

    mass_label = format_mass_for_filename(mass)
    if output_prefix == DEFAULT_OUTPUT_PREFIX:
        return f"moire_bhz_scan_{suffix}_m_{mass_label}"
    return f"{output_prefix}_{suffix}_m_{mass_label}"


def format_mass_for_filename(mass: float) -> str:
    """Return a filesystem-friendly mass label."""

    text = f"{mass:g}".replace("-", "minus").replace(".", "p")
    return text.replace("+", "plus")


def save_heatmap(
    figure_dir: Path,
    filename_base: str,
    grid: np.ndarray,
    a_m_values: list[float],
    v0_values: list[float],
    *,
    title: str,
    subtitle: str,
    colorbar_label: str,
) -> None:
    """Save one heatmap as PDF and PNG."""

    masked = np.ma.masked_invalid(grid)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(color="white")
    fig, ax = plt.subplots(figsize=(6.2, 4.4), constrained_layout=True)
    image = ax.imshow(masked, origin="lower", aspect="auto", cmap=cmap)
    ax.set_xticks(np.arange(len(a_m_values)))
    ax.set_xticklabels([f"{value:g}" for value in a_m_values])
    ax.set_yticks(np.arange(len(v0_values)))
    ax.set_yticklabels([f"{value:g}" for value in v0_values])
    ax.set_xlabel("aM")
    ax.set_ylabel("V0")
    ax.set_title(f"{title}\n{subtitle}")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label(colorbar_label)
    for suffix in ("pdf", "png"):
        fig.savefig(figure_dir / f"{filename_base}.{suffix}", dpi=200)
    plt.close(fig)


def print_top_candidates(rows: list[dict[str, object]]) -> None:
    """Print final top candidates to stdout."""

    for title, mode in (
        ("Top isolated spin-up by Delta/W", "spin_up"),
        ("Top isolated full-pair by Delta/W", "full_pair"),
    ):
        print(title)
        candidates = sorted_candidates(rows, mode=mode, key="flatness", descending=True)[:10]
        if not candidates:
            print("  none")
            continue
        for row in candidates:
            print("  " + format_candidate(row))


def main() -> None:
    """Run the flatness scan and write all outputs."""

    args = parse_args()
    config = scan_config_from_args(args)
    paths = output_paths(str(config["output_prefix"]))
    rows, points = scan_parameter_grid(
        config["m_values"],
        config["a_m_values"],
        config["v0_values"],
        int(config["cutoff"]),
        int(config["nk"]),
        int(config["max_bands"]),
        progress=True,
    )
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows, points, config)
    write_summary(paths["summary"], rows)
    generate_heatmaps(
        paths["figure_dir"],
        rows,
        config["m_values"],
        config["a_m_values"],
        config["v0_values"],
        int(config["cutoff"]),
        int(config["nk"]),
        int(config["max_bands"]),
        str(config["output_prefix"]),
    )
    max_split = max((point["max_pair_splitting"] for point in points), default=np.nan)
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['summary']}")
    print(f"Maximum pair splitting observed: {max_split:.6e}")
    print_top_candidates(rows)


if __name__ == "__main__":
    main()
