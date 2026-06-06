"""Compute sewn FHS Chern diagnostics for exact spin-up QWZ supercell bands."""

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
from bhzmoire.supercell_topology import supercell_band_chern  # noqa: E402


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUTPUT_PREFIX = "qwz_supercell_chern_candidates"
DEFAULT_CANDIDATES = [
    {"m": -1.0, "aM": 20, "V0": 1.2, "band": 0},
    {"m": -1.0, "aM": 20, "V0": 0.8, "band": 0},
    {"m": -1.0, "aM": 16, "V0": 1.2, "band": 11},
    {"m": -1.5, "aM": 20, "V0": 0.8, "band": 1},
    {"m": -0.5, "aM": 12, "V0": 1.2, "band": 8},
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
    "direct_gap",
    "lower_gap",
    "upper_gap",
    "isolated",
    "reliable",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk", type=int, default=21)
    parser.add_argument("--candidates-file", type=Path)
    parser.add_argument("--bands-around", type=int, default=1)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    return parser.parse_args()


def output_paths(output_prefix: str) -> dict[str, Path]:
    data_dir = REPO_ROOT / "data" / "processed"
    figure_dir = REPO_ROOT / "figures" / "single_particle"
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
            rows.append(
                {
                    "m": float(row["m"]),
                    "aM": int(row["aM"]),
                    "V0": float(row["V0"]),
                    "band": int(row["band"]),
                }
            )
    if not rows:
        raise ValueError(f"No candidates found in {path}.")
    return rows


def candidate_tag(candidate: dict[str, float | int]) -> str:
    def format_number(value: float) -> str:
        text = f"{value:g}".replace("-", "m").replace(".", "p")
        return text

    return (
        f"m{format_number(float(candidate['m']))}_"
        f"aM{int(candidate['aM'])}_"
        f"V0{format_number(float(candidate['V0']))}_"
        f"band{int(candidate['band'])}"
    )


def run_candidates(
    candidates: list[dict[str, float | int]],
    nk: int,
    bands_around: int,
) -> tuple[list[dict[str, object]], dict[str, dict[str, object]]]:
    rows: list[dict[str, object]] = []
    data: dict[str, dict[str, object]] = {}
    for index, candidate in enumerate(candidates, start=1):
        tag = candidate_tag(candidate)
        mass = float(candidate["m"])
        a_m = int(candidate["aM"])
        v0 = float(candidate["V0"])
        band = int(candidate["band"])
        print(
            f"[{index}/{len(candidates)}] {tag}: computing sewn FHS Chern on Nk={nk}",
            flush=True,
        )
        result = supercell_band_chern(
            mass,
            a_m,
            v0,
            nk,
            band=band,
            bands_around=bands_around,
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
            "chern_no_sewing": float(result["chern_no_sewing"]),
            "bandwidth": float(result["bandwidth"]),
            "gap": float(result["gap"]),
            "flatness": float(result["flatness"]),
            "direct_gap": float(result["direct_gap"]),
            "lower_gap": float(result["lower_gap"]),
            "upper_gap": float(result["upper_gap"]),
            "isolated": bool(result["isolated"]),
            "reliable": bool(result["reliable"]),
        }
        rows.append(row)
        data[tag] = result
        if not row["reliable"]:
            print(f"WARNING: {tag} is not isolated on the Nk={nk} mesh.", flush=True)
    return rows, data


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(path: Path, rows: list[dict[str, object]], data: dict[str, dict[str, object]]) -> None:
    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "exact spin-up QWZ supercell sewn FHS topology"
        handle.create_dataset("rows/tag", data=np.array([row["tag"] for row in rows], dtype=object), dtype=string_dtype)
        for column in CSV_COLUMNS:
            if column == "tag":
                continue
            if column in ("aM", "Nk", "band", "dimension", "chern_rounded"):
                dtype = int
            elif column in ("isolated", "reliable"):
                dtype = bool
            else:
                dtype = float
            handle.create_dataset(f"rows/{column}", data=np.array([row[column] for row in rows], dtype=dtype))

        candidates_group = handle.create_group("candidates")
        for row in rows:
            tag = str(row["tag"])
            result = data[tag]
            mesh = result["mesh"]
            group = candidates_group.create_group(tag)
            for column in CSV_COLUMNS:
                if column != "tag":
                    group.attrs[column] = row[column]
            group.create_dataset("momenta", data=mesh.momenta)
            group.create_dataset("eigenvalues", data=mesh.eigenvalues)
            group.create_dataset("target_eigenvectors", data=mesh.eigenvectors[:, :, int(row["band"]) - mesh.band_offset, :])
            group.create_dataset("berry_curvature_phase", data=result["curvature"])
            group.create_dataset("berry_curvature_phase_no_sewing", data=result["curvature_no_sewing"])


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        "Exact spin-up QWZ supercell Chern diagnostics.\n",
        "FHS Chern numbers use boundary sewing matrices for reduced-zone links.\n\n",
    ]
    for row in rows:
        warning = "" if row["reliable"] else " WARNING: not isolated on mesh"
        lines.append(
            f"{row['tag']}: C={row['chern']:+.12f} "
            f"(rounded {row['chern_rounded']:+d}), no-sewing={row['chern_no_sewing']:+.12f}, "
            f"W={row['bandwidth']:.6e}, Delta={row['gap']:.6e}, "
            f"Delta/W={row['flatness']:.6e}, direct_gap={row['direct_gap']:.6e}.{warning}\n"
        )
    path.write_text("".join(lines), encoding="ascii")


def make_figures(
    figure_dir: Path,
    output_prefix: str,
    rows: list[dict[str, object]],
    data: dict[str, dict[str, object]],
    bands_around: int,
) -> list[Path]:
    paths: list[Path] = []
    for row in rows:
        tag = str(row["tag"])
        berry_name = figure_name(output_prefix, "berry", tag)
        band_name = figure_name(output_prefix, "chern", tag, suffix="bands")
        paths.extend(plot_berry_curvature(figure_dir, berry_name, row, data[tag]))
        paths.extend(plot_band_path(figure_dir, band_name, row, bands_around))
    return paths


def figure_name(output_prefix: str, kind: str, tag: str, *, suffix: str | None = None) -> str:
    if output_prefix == DEFAULT_OUTPUT_PREFIX:
        base = f"qwz_supercell_{kind}_candidate_{tag}"
    else:
        base = f"{output_prefix}_{kind}_candidate_{tag}"
    if suffix is not None:
        base = f"{base}_{suffix}"
    return base


def plot_berry_curvature(
    figure_dir: Path,
    name: str,
    row: dict[str, object],
    result: dict[str, object],
) -> list[Path]:
    curvature = np.asarray(result["curvature"], dtype=float)
    fig, ax = plt.subplots(figsize=(4.8, 4.1), constrained_layout=True)
    vmax = max(float(np.max(np.abs(curvature))), 1e-15)
    image = ax.imshow(
        curvature.T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-vmax,
        vmax=vmax,
        interpolation="nearest",
    )
    ax.set_xlabel("kx mesh index")
    ax.set_ylabel("ky mesh index")
    ax.set_title(f"{row['tag']}, C={row['chern']:+.3f}")
    fig.colorbar(image, ax=ax, label="FHS plaquette phase")
    return save_figure(fig, figure_dir, name)


def plot_band_path(
    figure_dir: Path,
    name: str,
    row: dict[str, object],
    bands_around: int,
) -> list[Path]:
    mass = float(row["m"])
    a_m = int(row["aM"])
    v0 = float(row["V0"])
    band = int(row["band"])
    dim = int(row["dimension"])
    lower = max(0, band - max(2, bands_around))
    upper = min(dim - 1, band + max(2, bands_around))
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
        color = "tab:red" if global_band == band else "0.35"
        linewidth = 2.0 if global_band == band else 0.8
        zorder = 3 if global_band == band else 1
        ax.plot(distances, values[:, local], color=color, lw=linewidth, zorder=zorder)
    ax.set_xlim(distances[0], distances[-1])
    ax.set_ylabel("Energy")
    ax.set_xticks([distances[tick] for tick in ticks])
    ax.set_xticklabels(["Gamma", "X", "M", "Gamma"])
    ax.set_title(f"{row['tag']}, band {band}")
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
    rows, data = run_candidates(candidates, args.nk, args.bands_around)
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows, data)
    write_summary(paths["summary"], rows)
    figure_paths = make_figures(paths["figure_dir"], args.output_prefix, rows, data, args.bands_around)
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['summary']}")
    for path in figure_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
