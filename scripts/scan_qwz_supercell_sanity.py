"""Run exact spin-up QWZ supercell sanity scans."""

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

from bhzmoire.plane_wave import uniform_mbz_mesh  # noqa: E402
from bhzmoire.supercell import diagonalize_spin_up_qwz_supercell  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUTPUT_PREFIX = "qwz_supercell_sanity_scan"
DEFAULT_BANDS = [0, 1, 2, 3]
DEFAULT_V0_VALUES = [0.0, 0.1, 0.2, 0.4, 0.8, 1.2]
DEFAULT_AM_VALUES = [6, 8, 10, 12, 16, 20]
CSV_COLUMNS = [
    "scan",
    "m",
    "aM",
    "V0",
    "Nk",
    "band",
    "dimension",
    "bandwidth",
    "gap",
    "flatness",
    "lower_gap",
    "upper_gap",
]


def parse_args() -> argparse.Namespace:
    """Return command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk", type=int, default=15)
    parser.add_argument("--bands", default=",".join(map(str, DEFAULT_BANDS)))
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--quick", action="store_true", help="Run a tiny smoke-test scan.")
    return parser.parse_args()


def scan_config_from_args(args: argparse.Namespace) -> dict[str, object]:
    """Return concrete scan settings."""

    if args.quick:
        return {
            "nk": 5,
            "bands": [0, 1],
            "output_prefix": args.output_prefix,
            "v0_values": [0.0, 0.4],
            "a_m_values": [4, 6],
        }
    return {
        "nk": args.nk,
        "bands": parse_int_list(args.bands),
        "output_prefix": args.output_prefix,
        "v0_values": DEFAULT_V0_VALUES,
        "a_m_values": DEFAULT_AM_VALUES,
    }


def parse_int_list(text: str) -> list[int]:
    """Parse a comma-separated integer list."""

    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError("Expected at least one integer value.")
    return [int(value) for value in values]


def output_paths(output_prefix: str, root: Path = REPO_ROOT) -> dict[str, Path]:
    """Return output paths."""

    data_dir = root / "data" / "processed"
    figure_dir = root / "figures" / "single_particle"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    return {
        "h5": data_dir / f"{output_prefix}.h5",
        "csv": data_dir / f"{output_prefix}_summary.csv",
        "summary": figure_dir / f"{output_prefix}_summary.txt",
        "figure_dir": figure_dir,
    }


def default_scan_specs(
    *,
    v0_values: list[float] = DEFAULT_V0_VALUES,
    a_m_values: list[int] = DEFAULT_AM_VALUES,
) -> list[dict[str, object]]:
    """Return the default sanity-scan parameter families."""

    return [
        {
            "scan": "v0_at_aM20",
            "m": -1.0,
            "a_m_values": [20],
            "v0_values": v0_values,
        },
        {
            "scan": "aM_at_V0p8",
            "m": -1.0,
            "a_m_values": a_m_values,
            "v0_values": [0.8],
        },
        {
            "scan": "aM_at_V1p2",
            "m": -1.0,
            "a_m_values": a_m_values,
            "v0_values": [1.2],
        },
    ]


def run_scan(
    scan_specs: list[dict[str, object]],
    bands: list[int],
    nk: int,
    *,
    progress: bool = True,
) -> list[dict[str, object]]:
    """Return long-form exact-supercell scan rows."""

    rows: list[dict[str, object]] = []
    total = sum(len(spec["a_m_values"]) * len(spec["v0_values"]) for spec in scan_specs)
    step = 0
    for spec in scan_specs:
        scan_name = str(spec["scan"])
        mass = float(spec["m"])
        for a_m in spec["a_m_values"]:
            for v0 in spec["v0_values"]:
                step += 1
                if progress:
                    print(
                        f"[{step}/{total}] {scan_name} m={mass:+.4g}, "
                        f"aM={int(a_m)}, V0={float(v0):g}, Nk={nk}",
                        flush=True,
                    )
                rows.extend(compute_scan_point(scan_name, mass, int(a_m), float(v0), bands, nk))
    return rows


def compute_scan_point(
    scan_name: str,
    mass: float,
    a_m: int,
    v0: float,
    bands: list[int],
    nk: int,
) -> list[dict[str, object]]:
    """Compute metric rows for one exact-supercell parameter point."""

    if not bands:
        raise ValueError("Expected at least one band.")
    max_band = max(bands)
    dim = 2 * a_m * a_m
    if max_band + 1 >= dim:
        raise ValueError(f"Need a neighbor above band {max_band}, but dimension is {dim}.")
    values = selected_exact_bands(mass, a_m, v0, nk, upper_band=max_band + 1)
    return [
        metric_row(scan_name, mass, a_m, v0, nk, band, dim, band_diagnostics(values, band))
        for band in bands
    ]


def selected_exact_bands(
    mass: float,
    a_m: int,
    v0: float,
    nk: int,
    *,
    upper_band: int,
) -> np.ndarray:
    """Return exact-supercell bands ``0..upper_band`` on the uniform mBZ mesh."""

    mesh = uniform_mbz_mesh(nk, float(a_m))
    values = np.empty((nk, nk, upper_band + 1), dtype=float)
    for ix in range(nk):
        for iy in range(nk):
            kx, ky = mesh[ix, iy]
            values[ix, iy] = diagonalize_spin_up_qwz_supercell(
                kx,
                ky,
                mass,
                a_m,
                v0,
                subset_by_index=(0, upper_band),
            )
    return values


def band_diagnostics(bands: np.ndarray, band: int) -> dict[str, float]:
    """Return bandwidth, neighbor gap, and flatness for one band."""

    flat = bands.reshape(-1, bands.shape[-1])
    if not 0 <= band < flat.shape[-1]:
        raise ValueError(f"Band index {band} outside range 0..{flat.shape[-1] - 1}.")
    band_min = np.min(flat, axis=0)
    band_max = np.max(flat, axis=0)
    lower_gap = np.nan if band == 0 else band_min[band] - band_max[band - 1]
    upper_gap = np.nan if band + 1 == flat.shape[-1] else band_min[band + 1] - band_max[band]
    gap = np.nanmin([lower_gap, upper_gap])
    bandwidth = band_max[band] - band_min[band]
    flatness = gap / bandwidth if bandwidth > 0.0 else np.nan
    return {
        "bandwidth": float(bandwidth),
        "gap": float(gap),
        "flatness": float(flatness),
        "lower_gap": float(lower_gap),
        "upper_gap": float(upper_gap),
    }


def metric_row(
    scan_name: str,
    mass: float,
    a_m: int,
    v0: float,
    nk: int,
    band: int,
    dimension: int,
    metrics: dict[str, float],
) -> dict[str, object]:
    """Return one long-form metric row."""

    return {
        "scan": scan_name,
        "m": float(mass),
        "aM": int(a_m),
        "V0": float(v0),
        "Nk": int(nk),
        "band": int(band),
        "dimension": int(dimension),
        **metrics,
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write long-form scan rows."""

    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(
    path: Path,
    rows: list[dict[str, object]],
    scan_specs: list[dict[str, object]],
    bands: list[int],
    nk: int,
) -> None:
    """Write scan rows to HDF5."""

    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "exact spin-up QWZ supercell sanity scan"
        handle.attrs["Nk"] = nk
        handle.attrs["bands"] = np.array(bands, dtype=int)
        handle.create_dataset("rows/scan", data=np.array([row["scan"] for row in rows], dtype=object), dtype=string_dtype)
        for column in CSV_COLUMNS:
            if column == "scan":
                continue
            dtype = int if column in ("aM", "Nk", "band", "dimension") else float
            handle.create_dataset(f"rows/{column}", data=np.array([row[column] for row in rows], dtype=dtype))
        specs_group = handle.create_group("scan_specs")
        specs_group.create_dataset(
            "scan",
            data=np.array([spec["scan"] for spec in scan_specs], dtype=object),
            dtype=string_dtype,
        )
        specs_group.create_dataset("m", data=np.array([spec["m"] for spec in scan_specs], dtype=float))


def write_summary(path: Path, rows: list[dict[str, object]]) -> dict[str, bool]:
    """Write a readable summary and return trend flags."""

    trends = summarize_trends(rows)
    lines = [
        "Exact spin-up QWZ supercell sanity scan.\n",
        "Rows report bandwidth W, isolation gap Delta, and Delta/W for low bands.\n\n",
        f"W decreases with increasing V0: {trends['w_decreases_with_v0']}\n",
        f"W decreases with increasing aM at V0=0.8: {trends['w_decreases_with_am_v0p8']}\n",
        f"W decreases with increasing aM at V0=1.2: {trends['w_decreases_with_am_v1p2']}\n",
        f"V0=0 folded bands are dispersive: {trends['v0_zero_dispersive']}\n",
        f"Machine-flat bands only in large-aM, large-V0 regime: {trends['machine_flat_only_large_am_large_v0']}\n\n",
    ]
    for scan_name in ("v0_at_aM20", "aM_at_V0p8", "aM_at_V1p2"):
        lines.append(f"[{scan_name}]\n")
        for row in [row for row in rows if row["scan"] == scan_name]:
            lines.append(
                f"m={row['m']:+.3g} aM={row['aM']:2d} V0={row['V0']:.3g} "
                f"band={row['band']} W={row['bandwidth']:.6e} "
                f"Delta={row['gap']:.6e} Delta/W={row['flatness']:.6e}\n"
            )
        lines.append("\n")
    path.write_text("".join(lines), encoding="ascii")
    return trends


def summarize_trends(rows: list[dict[str, object]]) -> dict[str, bool]:
    """Return coarse monotonicity and regime flags for the requested report."""

    return {
        "w_decreases_with_v0": all(
            is_nonincreasing(series_for(rows, "v0_at_aM20", band, "V0", "bandwidth"))
            for band in sorted({int(row["band"]) for row in rows if row["scan"] == "v0_at_aM20"})
        ),
        "w_decreases_with_am_v0p8": all(
            is_nonincreasing(series_for(rows, "aM_at_V0p8", band, "aM", "bandwidth"))
            for band in sorted({int(row["band"]) for row in rows if row["scan"] == "aM_at_V0p8"})
        ),
        "w_decreases_with_am_v1p2": all(
            is_nonincreasing(series_for(rows, "aM_at_V1p2", band, "aM", "bandwidth"))
            for band in sorted({int(row["band"]) for row in rows if row["scan"] == "aM_at_V1p2"})
        ),
        "v0_zero_dispersive": any(
            float(row["bandwidth"]) > 1e-10
            for row in rows
            if row["scan"] == "v0_at_aM20" and abs(float(row["V0"])) < 1e-15
        ),
        "machine_flat_only_large_am_large_v0": machine_flat_only_large_am_large_v0(rows),
    }


def series_for(
    rows: list[dict[str, object]],
    scan_name: str,
    band: int,
    x_key: str,
    y_key: str,
) -> list[float]:
    """Return a sorted y-series for one scan and band."""

    selected = [
        row for row in rows if row["scan"] == scan_name and int(row["band"]) == band
    ]
    selected.sort(key=lambda row: float(row[x_key]))
    return [float(row[y_key]) for row in selected]


def is_nonincreasing(values: list[float], *, rtol: float = 1e-10, atol: float = 1e-14) -> bool:
    """Return whether a series is nonincreasing within numerical tolerance."""

    return all(next_value <= value + atol + rtol * abs(value) for value, next_value in zip(values[:-1], values[1:]))


def machine_flat_only_large_am_large_v0(rows: list[dict[str, object]]) -> bool:
    """Return whether machine-flat rows are confined to large ``aM`` and large ``V0``."""

    flat_rows = [row for row in rows if float(row["bandwidth"]) < 1e-10]
    return bool(flat_rows) and all(int(row["aM"]) >= 16 and float(row["V0"]) >= 0.8 for row in flat_rows)


def make_figures(figure_dir: Path, rows: list[dict[str, object]]) -> list[Path]:
    """Save the requested PDF/PNG figures and return their paths."""

    figure_specs = [
        ("qwz_supercell_sanity_W_vs_V0_aM20", "v0_at_aM20", "V0", "bandwidth", "V0", "W"),
        ("qwz_supercell_sanity_Delta_vs_V0_aM20", "v0_at_aM20", "V0", "gap", "V0", "Delta"),
        ("qwz_supercell_sanity_W_vs_aM_V0p8", "aM_at_V0p8", "aM", "bandwidth", "aM", "W"),
        ("qwz_supercell_sanity_W_vs_aM_V1p2", "aM_at_V1p2", "aM", "bandwidth", "aM", "W"),
    ]
    paths: list[Path] = []
    for name, scan_name, x_key, y_key, x_label, y_label in figure_specs:
        paths.extend(plot_metric(figure_dir, name, rows, scan_name, x_key, y_key, x_label, y_label))
    paths.extend(plot_flatness_vs_am_combined(figure_dir, rows))
    return paths


def plot_metric(
    figure_dir: Path,
    name: str,
    rows: list[dict[str, object]],
    scan_name: str,
    x_key: str,
    y_key: str,
    x_label: str,
    y_label: str,
) -> list[Path]:
    """Plot one metric for all bands in one scan family."""

    fig, ax = plt.subplots(figsize=(5.4, 3.6), constrained_layout=True)
    for band in sorted({int(row["band"]) for row in rows if row["scan"] == scan_name}):
        selected = [row for row in rows if row["scan"] == scan_name and int(row["band"]) == band]
        selected.sort(key=lambda row: float(row[x_key]))
        ax.plot(
            [float(row[x_key]) for row in selected],
            [float(row[y_key]) for row in selected],
            marker="o",
            lw=1.5,
            label=f"band {band}",
        )
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    return save_figure(fig, figure_dir, name)


def plot_flatness_vs_am_combined(figure_dir: Path, rows: list[dict[str, object]]) -> list[Path]:
    """Plot Delta/W versus aM for V0=0.8 and V0=1.2."""

    fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
    styles = {"aM_at_V0p8": ("V0=0.8", "-"), "aM_at_V1p2": ("V0=1.2", "--")}
    for scan_name, (prefix, linestyle) in styles.items():
        for band in sorted({int(row["band"]) for row in rows if row["scan"] == scan_name}):
            selected = [row for row in rows if row["scan"] == scan_name and int(row["band"]) == band]
            selected.sort(key=lambda row: float(row["aM"]))
            ax.plot(
                [float(row["aM"]) for row in selected],
                [float(row["flatness"]) for row in selected],
                marker="o",
                lw=1.4,
                ls=linestyle,
                label=f"{prefix}, band {band}",
            )
    ax.set_xlabel("aM")
    ax.set_ylabel("Delta/W")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.grid(alpha=0.25)
    return save_figure(fig, figure_dir, "qwz_supercell_sanity_flatness_vs_aM")


def save_figure(fig: plt.Figure, figure_dir: Path, name: str) -> list[Path]:
    """Save one figure as PDF and PNG."""

    paths = [figure_dir / f"{name}.pdf", figure_dir / f"{name}.png"]
    for path in paths:
        fig.savefig(path, dpi=200)
    plt.close(fig)
    return paths


def main() -> None:
    """Run the sanity scan workflow."""

    args = parse_args()
    config = scan_config_from_args(args)
    paths = output_paths(str(config["output_prefix"]))
    scan_specs = default_scan_specs(
        v0_values=list(config["v0_values"]),
        a_m_values=list(config["a_m_values"]),
    )
    bands = list(config["bands"])
    nk = int(config["nk"])
    rows = run_scan(scan_specs, bands, nk, progress=True)
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows, scan_specs, bands, nk)
    write_summary(paths["summary"], rows)
    figure_paths = make_figures(paths["figure_dir"], rows)
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['summary']}")
    for path in figure_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
