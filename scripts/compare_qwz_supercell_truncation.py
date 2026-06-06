"""Compare exact integer-QWZ folding against cutoff plane-wave truncation."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import h5py

os.environ.setdefault("MPLCONFIGDIR", "/tmp/bhzmoire_mplconfig")

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from bhzmoire.bhz import h_up  # noqa: E402
from bhzmoire.plane_wave import diagonalize_uniform_mesh, uniform_mbz_mesh  # noqa: E402
from bhzmoire.supercell import diagonalize_spin_up_qwz_supercell  # noqa: E402


DEFAULT_CANDIDATES = [
    {"m": -1.0, "aM": 20, "V0": 1.2, "band": 0},
    {"m": -1.0, "aM": 20, "V0": 0.8, "band": 0},
    {"m": -1.0, "aM": 16, "V0": 1.2, "band": 11},
    {"m": -1.5, "aM": 20, "V0": 0.8, "band": 1},
]
CSV_COLUMNS = [
    "candidate_id",
    "tag",
    "solver",
    "m",
    "aM",
    "V0",
    "band",
    "Nk",
    "cutoff",
    "dimension",
    "bandwidth",
    "gap",
    "flatness",
    "lower_gap",
    "upper_gap",
    "direct_lower_gap",
    "direct_upper_gap",
]


def parse_args() -> argparse.Namespace:
    """Return command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk", type=int, default=15)
    parser.add_argument("--cutoff-values", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--output-prefix", default="moire_bhz_supercell_truncation_compare")
    return parser.parse_args()


def output_paths(output_prefix: str) -> dict[str, Path]:
    """Return output paths."""

    data_dir = REPO_ROOT / "data" / "processed"
    figure_dir = REPO_ROOT / "figures" / "single_particle"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    return {
        "csv": data_dir / f"{output_prefix}_summary.csv",
        "h5": data_dir / f"{output_prefix}.h5",
        "summary": figure_dir / f"{output_prefix}_summary.txt",
    }


def compare_candidates(
    candidates: list[dict[str, float | int]],
    nk: int,
    cutoff_values: list[int],
    *,
    progress: bool = True,
) -> list[dict[str, object]]:
    """Return exact and cutoff-truncated diagnostics for selected candidates."""

    rows = []
    for candidate_id, candidate in enumerate(candidates):
        if progress:
            print(f"exact {candidate_tag(candidate_id, candidate)} Nk={nk}", flush=True)
        exact_bands = exact_selected_bands(candidate, nk)
        rows.append(metric_row(candidate_id, candidate, "exact_supercell", nk, -1, exact_bands, 2 * int(candidate["aM"]) ** 2))
        for cutoff in cutoff_values:
            if progress:
                print(f"cutoff {candidate_tag(candidate_id, candidate)} cutoff={cutoff} Nk={nk}", flush=True)
            _, bands = diagonalize_uniform_mesh(
                nk,
                float(candidate["m"]),
                float(candidate["aM"]),
                cutoff,
                float(candidate["V0"]),
                internal_hamiltonian=h_up,
                n_internal=2,
            )
            rows.append(
                metric_row(
                    candidate_id,
                    candidate,
                    "cutoff_plane_wave",
                    nk,
                    cutoff,
                    bands,
                    bands.shape[-1],
                )
            )
    return rows


def exact_selected_bands(candidate: dict[str, float | int], nk: int) -> np.ndarray:
    """Return exact eigenvalue columns needed for the candidate and neighbors."""

    band = int(candidate["band"])
    a_m = int(candidate["aM"])
    dim = 2 * a_m * a_m
    lower = max(0, band - 1)
    upper = min(dim - 1, band + 1)
    mesh = uniform_mbz_mesh(nk, float(a_m))
    values = np.empty((nk, nk, upper - lower + 1), dtype=float)
    for ix in range(nk):
        for iy in range(nk):
            kx, ky = mesh[ix, iy]
            values[ix, iy] = diagonalize_spin_up_qwz_supercell(
                kx,
                ky,
                float(candidate["m"]),
                a_m,
                float(candidate["V0"]),
                subset_by_index=(lower, upper),
            )
    return values


def metric_row(
    candidate_id: int,
    candidate: dict[str, float | int],
    solver: str,
    nk: int,
    cutoff: int,
    bands: np.ndarray,
    dimension: int,
) -> dict[str, object]:
    """Return one diagnostic row."""

    band = int(candidate["band"])
    local_band = 0 if solver == "exact_supercell" and band == 0 else 1 if solver == "exact_supercell" else band
    metrics = band_diagnostics(bands, local_band)
    return {
        "candidate_id": candidate_id,
        "tag": candidate_tag(candidate_id, candidate),
        "solver": solver,
        "m": float(candidate["m"]),
        "aM": int(candidate["aM"]),
        "V0": float(candidate["V0"]),
        "band": band,
        "Nk": nk,
        "cutoff": cutoff,
        "dimension": dimension,
        **metrics,
    }


def band_diagnostics(bands: np.ndarray, band: int) -> dict[str, float]:
    """Return band diagnostics from a band array containing neighbor columns."""

    flat = bands.reshape(-1, bands.shape[-1])
    band_min = np.min(flat, axis=0)
    band_max = np.max(flat, axis=0)
    lower_gap = np.nan if band == 0 else band_min[band] - band_max[band - 1]
    upper_gap = np.nan if band + 1 == flat.shape[-1] else band_min[band + 1] - band_max[band]
    direct_lower = np.nan if band == 0 else np.min(flat[:, band] - flat[:, band - 1])
    direct_upper = np.nan if band + 1 == flat.shape[-1] else np.min(flat[:, band + 1] - flat[:, band])
    gap = np.nanmin([lower_gap, upper_gap])
    bandwidth = band_max[band] - band_min[band]
    flatness = gap / bandwidth if bandwidth > 0.0 else np.nan
    return {
        "bandwidth": float(bandwidth),
        "gap": float(gap),
        "flatness": float(flatness),
        "lower_gap": float(lower_gap),
        "upper_gap": float(upper_gap),
        "direct_lower_gap": float(direct_lower),
        "direct_upper_gap": float(direct_upper),
    }


def candidate_tag(candidate_id: int, candidate: dict[str, float | int]) -> str:
    """Return stable candidate tag."""

    return (
        f"c{candidate_id:02d}_m{_fmt(float(candidate['m']))}_aM{int(candidate['aM'])}"
        f"_V0{_fmt(float(candidate['V0']))}_b{int(candidate['band'])}"
    )


def _fmt(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write comparison CSV."""

    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(path: Path, rows: list[dict[str, object]], nk: int, cutoff_values: list[int]) -> None:
    """Write comparison HDF5."""

    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "exact QWZ supercell versus cutoff plane wave"
        handle.attrs["Nk"] = nk
        handle.attrs["cutoff_values"] = np.array(cutoff_values, dtype=int)
        handle.create_dataset("rows/tag", data=np.array([row["tag"] for row in rows], dtype=object), dtype=string_dtype)
        handle.create_dataset("rows/solver", data=np.array([row["solver"] for row in rows], dtype=object), dtype=string_dtype)
        for column in CSV_COLUMNS:
            if column in ("tag", "solver"):
                continue
            dtype = int if column in ("candidate_id", "aM", "band", "Nk", "cutoff", "dimension") else float
            handle.create_dataset(f"rows/{column}", data=np.array([row[column] for row in rows], dtype=dtype))


def write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    """Write readable comparison summary."""

    lines = [
        "Exact commensurate folding keeps 2*aM*aM spin-up states and periodic folded-index couplings.\n",
        "Cutoff plane-wave results use a finite square reciprocal cutoff and can show truncation artifacts.\n\n",
    ]
    for tag in sorted({row["tag"] for row in rows}):
        lines.append(f"[{tag}]\n")
        for row in [row for row in rows if row["tag"] == tag]:
            cutoff = "exact" if row["cutoff"] < 0 else f"cutoff={row['cutoff']}"
            lines.append(
                f"{row['solver']:17s} {cutoff:8s} dim={row['dimension']:4d} "
                f"W={row['bandwidth']:.6e} Delta={row['gap']:.6e} "
                f"Delta/W={row['flatness']:.6e} "
                f"lower={row['lower_gap']:.6e} upper={row['upper_gap']:.6e}\n"
            )
        lines.append("\n")
    path.write_text("".join(lines), encoding="ascii")


def main() -> None:
    """Run comparison."""

    args = parse_args()
    paths = output_paths(args.output_prefix)
    rows = compare_candidates(DEFAULT_CANDIDATES, args.nk, args.cutoff_values, progress=True)
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows, args.nk, args.cutoff_values)
    write_summary(paths["summary"], rows)
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['summary']}")
    for row in rows:
        if row["solver"] == "exact_supercell":
            print(
                f"{row['tag']} exact W={row['bandwidth']:.6e} "
                f"Delta={row['gap']:.6e} Delta/W={row['flatness']:.6e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
