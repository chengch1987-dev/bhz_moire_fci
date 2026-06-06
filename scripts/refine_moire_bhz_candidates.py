"""Refine selected noninteracting moire BHZ flatness candidates."""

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
    diagonalize_path,
    diagonalize_uniform_mesh,
    max_adjacent_pair_splitting,
    square_mbz_path,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DEFAULT_OUTPUT_PREFIX = "moire_bhz_candidate_refinement"
DEFAULT_CANDIDATES = [
    {"m": -0.5, "aM": 12.0, "V0": 1.2, "band": 8},
    {"m": -1.0, "aM": 20.0, "V0": 1.2, "band": 0},
    {"m": -1.0, "aM": 16.0, "V0": 1.2, "band": 9},
    {"m": -1.0, "aM": 16.0, "V0": 1.2, "band": 11},
    {"m": -1.0, "aM": 20.0, "V0": 0.8, "band": 0},
    {"m": -0.5, "aM": 8.0, "V0": 1.2, "band": 3},
    {"m": -1.5, "aM": 20.0, "V0": 0.8, "band": 1},
]
CSV_COLUMNS = [
    "candidate_id",
    "tag",
    "m",
    "aM",
    "V0",
    "band",
    "cutoff",
    "Nk",
    "bandwidth",
    "gap",
    "flatness",
    "lower_gap",
    "upper_gap",
    "direct_lower_gap",
    "direct_upper_gap",
    "pair_bandwidth",
    "pair_gap",
    "pair_flatness",
    "pair_lower_gap",
    "pair_upper_gap",
    "pair_direct_lower_gap",
    "pair_direct_upper_gap",
    "max_pair_splitting",
    "metric_disagreement",
]


def parse_args() -> argparse.Namespace:
    """Return command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates-file", type=Path, default=None)
    parser.add_argument("--nk-values", type=int, nargs="+", default=[15, 21, 31])
    parser.add_argument("--cutoff-values", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    return parser.parse_args()


def output_paths(output_prefix: str, root: Path = REPO_ROOT) -> dict[str, Path]:
    """Return output paths for refinement products."""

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


def load_candidates(path: Path | None) -> list[dict[str, float | int]]:
    """Load candidates from CSV or return defaults."""

    if path is None:
        return [candidate.copy() for candidate in DEFAULT_CANDIDATES]
    candidates = []
    with path.open(newline="", encoding="ascii") as handle:
        reader = csv.DictReader(handle)
        required = {"m", "aM", "V0", "band"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Candidate file must contain columns {sorted(required)}.")
        for row in reader:
            candidates.append(
                {
                    "m": float(row["m"]),
                    "aM": float(row["aM"]),
                    "V0": float(row["V0"]),
                    "band": int(row["band"]),
                }
            )
    return candidates


def refine_candidates(
    candidates: list[dict[str, float | int]],
    nk_values: list[int],
    cutoff_values: list[int],
    *,
    progress: bool = True,
) -> list[dict[str, object]]:
    """Return refinement rows for all candidates and convergence settings."""

    rows = []
    total = len(candidates) * len(nk_values) * len(cutoff_values)
    step = 0
    for candidate_id, candidate in enumerate(candidates):
        for cutoff in cutoff_values:
            for nk in nk_values:
                step += 1
                if progress:
                    print(
                        f"[{step}/{total}] {candidate_tag(candidate_id, candidate)} "
                        f"cutoff={cutoff}, Nk={nk}",
                        flush=True,
                    )
                rows.append(compute_refinement_row(candidate_id, candidate, cutoff, nk))
    return rows


def compute_refinement_row(
    candidate_id: int,
    candidate: dict[str, float | int],
    cutoff: int,
    nk: int,
) -> dict[str, object]:
    """Compute one candidate refinement row."""

    mass = float(candidate["m"])
    a_m = float(candidate["aM"])
    v0 = float(candidate["V0"])
    band = int(candidate["band"])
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
    spin = band_diagnostics(spin_bands, band)
    pair = pair_diagnostics(full_bands, band)
    max_splitting = max_adjacent_pair_splitting(full_bands)
    disagreement = max(
        abs(spin["bandwidth"] - pair["bandwidth"]),
        abs(spin["gap"] - pair["gap"]),
        abs(spin["flatness"] - pair["flatness"]),
    )
    return {
        "candidate_id": candidate_id,
        "tag": candidate_tag(candidate_id, candidate),
        "m": mass,
        "aM": a_m,
        "V0": v0,
        "band": band,
        "cutoff": cutoff,
        "Nk": nk,
        "bandwidth": spin["bandwidth"],
        "gap": spin["gap"],
        "flatness": spin["flatness"],
        "lower_gap": spin["lower_gap"],
        "upper_gap": spin["upper_gap"],
        "direct_lower_gap": spin["direct_lower_gap"],
        "direct_upper_gap": spin["direct_upper_gap"],
        "pair_bandwidth": pair["bandwidth"],
        "pair_gap": pair["gap"],
        "pair_flatness": pair["flatness"],
        "pair_lower_gap": pair["lower_gap"],
        "pair_upper_gap": pair["upper_gap"],
        "pair_direct_lower_gap": pair["direct_lower_gap"],
        "pair_direct_upper_gap": pair["direct_upper_gap"],
        "max_pair_splitting": max_splitting,
        "metric_disagreement": disagreement,
    }


def band_diagnostics(bands: np.ndarray, band: int) -> dict[str, float]:
    """Return bandwidth and neighbor-gap diagnostics for one individual band."""

    flat = bands.reshape(-1, bands.shape[-1])
    if not 0 <= band < flat.shape[-1]:
        raise ValueError(f"Band index {band} outside range 0..{flat.shape[-1] - 1}.")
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


def pair_diagnostics(bands: np.ndarray, pair: int) -> dict[str, float]:
    """Return bandwidth and neighbor-gap diagnostics for one adjacent full-BHZ pair."""

    flat = bands.reshape(-1, bands.shape[-1])
    if flat.shape[-1] % 2 != 0:
        raise ValueError("Pair diagnostics require an even number of bands.")
    pair_bands = flat.reshape(flat.shape[0], -1, 2)
    if not 0 <= pair < pair_bands.shape[1]:
        raise ValueError(f"Pair index {pair} outside range 0..{pair_bands.shape[1] - 1}.")
    pair_min = np.min(pair_bands, axis=(0, 2))
    pair_max = np.max(pair_bands, axis=(0, 2))
    lower_gap = np.nan if pair == 0 else pair_min[pair] - pair_max[pair - 1]
    upper_gap = np.nan if pair + 1 == pair_bands.shape[1] else pair_min[pair + 1] - pair_max[pair]
    if pair == 0:
        direct_lower = np.nan
    else:
        direct_lower = np.min(pair_bands[:, pair, 0] - pair_bands[:, pair - 1, 1])
    if pair + 1 == pair_bands.shape[1]:
        direct_upper = np.nan
    else:
        direct_upper = np.min(pair_bands[:, pair + 1, 0] - pair_bands[:, pair, 1])
    gap = np.nanmin([lower_gap, upper_gap])
    bandwidth = pair_max[pair] - pair_min[pair]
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
    """Return a stable filesystem-safe candidate tag."""

    return (
        f"c{candidate_id:02d}_m{format_number(float(candidate['m']))}"
        f"_aM{format_number(float(candidate['aM']))}"
        f"_V0{format_number(float(candidate['V0']))}_b{int(candidate['band'])}"
    )


def format_number(value: float) -> str:
    """Return a compact filesystem-safe numeric label."""

    return f"{value:g}".replace("-", "m").replace(".", "p")


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write refinement rows to CSV."""

    with path.open("w", newline="", encoding="ascii") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_hdf5(
    path: Path,
    rows: list[dict[str, object]],
    candidates: list[dict[str, float | int]],
    nk_values: list[int],
    cutoff_values: list[int],
) -> None:
    """Write refinement results to HDF5."""

    string_dtype = h5py.string_dtype(encoding="ascii")
    with h5py.File(path, "w") as handle:
        handle.attrs["model"] = "square moire BHZ candidate refinement"
        handle.attrs["nk_values"] = np.array(nk_values, dtype=int)
        handle.attrs["cutoff_values"] = np.array(cutoff_values, dtype=int)
        handle.create_dataset("candidates/m", data=np.array([c["m"] for c in candidates], dtype=float))
        handle.create_dataset("candidates/aM", data=np.array([c["aM"] for c in candidates], dtype=float))
        handle.create_dataset("candidates/V0", data=np.array([c["V0"] for c in candidates], dtype=float))
        handle.create_dataset("candidates/band", data=np.array([c["band"] for c in candidates], dtype=int))
        handle.create_dataset(
            "rows/tag",
            data=np.array([row["tag"] for row in rows], dtype=object),
            dtype=string_dtype,
        )
        for column in CSV_COLUMNS:
            if column == "tag":
                continue
            if column in ("candidate_id", "band", "cutoff", "Nk"):
                dtype = int
            else:
                dtype = float
            handle.create_dataset(
                f"rows/{column}",
                data=np.array([row[column] for row in rows], dtype=dtype),
            )


def write_summary(path: Path, rows: list[dict[str, object]], candidates: list[dict[str, float | int]]) -> None:
    """Write readable convergence summary."""

    lines = []
    for candidate_id, candidate in enumerate(candidates):
        tag = candidate_tag(candidate_id, candidate)
        subset = [row for row in rows if row["candidate_id"] == candidate_id]
        lines.append(f"[{tag}]\n")
        lines.append(
            f"m={candidate['m']:+g}, aM={candidate['aM']:g}, "
            f"V0={candidate['V0']:g}, band={candidate['band']}\n"
        )
        for row in sorted(subset, key=lambda item: (int(item["cutoff"]), int(item["Nk"]))):
            lines.append(
                f"cutoff={row['cutoff']} Nk={row['Nk']} "
                f"W={row['bandwidth']:.6e} Delta={row['gap']:.6e} "
                f"Delta/W={row['flatness']:.6e} "
                f"lower={row['lower_gap']:.6e} upper={row['upper_gap']:.6e} "
                f"direct_lower={row['direct_lower_gap']:.6e} "
                f"direct_upper={row['direct_upper_gap']:.6e} "
                f"split={row['max_pair_splitting']:.3e} "
                f"agree={row['metric_disagreement']:.3e}\n"
            )
        lines.append("\n")
    path.write_text("".join(lines), encoding="ascii")


def generate_figures(
    figure_dir: Path,
    rows: list[dict[str, object]],
    candidates: list[dict[str, float | int]],
    nk_values: list[int],
    cutoff_values: list[int],
) -> None:
    """Generate candidate band and convergence figures."""

    for candidate_id, candidate in enumerate(candidates):
        tag = candidate_tag(candidate_id, candidate)
        max_cutoff = max(cutoff_values)
        max_nk = max(nk_values)
        save_candidate_band_plot(figure_dir, tag, candidate, max_cutoff, max_nk)
        subset = [row for row in rows if row["candidate_id"] == candidate_id]
        save_convergence_plot(figure_dir, tag, candidate, subset, "bandwidth", "W", "W_convergence")
        save_convergence_plot(figure_dir, tag, candidate, subset, "gap", "Delta", "gap_convergence")
        save_convergence_plot(
            figure_dir,
            tag,
            candidate,
            subset,
            "flatness",
            "Delta/W",
            "flatness_convergence",
        )


def save_candidate_band_plot(
    figure_dir: Path,
    tag: str,
    candidate: dict[str, float | int],
    cutoff: int,
    nk: int,
) -> None:
    """Save spin-up high-symmetry bands with candidate highlighted."""

    momenta, distances, tick_indices = square_mbz_path(float(candidate["aM"]), points_per_segment=101)
    bands = diagonalize_path(
        momenta,
        float(candidate["m"]),
        float(candidate["aM"]),
        cutoff,
        float(candidate["V0"]),
        internal_hamiltonian=h_up,
        n_internal=2,
    )
    band = int(candidate["band"])
    fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
    for index in range(bands.shape[1]):
        color = "tab:red" if index == band else "0.35"
        width = 2.0 if index == band else 0.7
        alpha = 1.0 if index == band else 0.45
        ax.plot(distances, bands[:, index], color=color, lw=width, alpha=alpha)
    for tick in tick_indices:
        ax.axvline(distances[tick], color="0.75", lw=0.8)
    ax.set_xlim(distances[0], distances[-1])
    ax.set_xticks([distances[tick] for tick in tick_indices])
    ax.set_xticklabels([r"$\Gamma$", "X", "M", r"$\Gamma$"])
    ax.set_ylabel("Energy")
    ax.set_title(
        f"spin-up candidate band {band}\n"
        f"m={candidate['m']:+g}, aM={candidate['aM']:g}, V0={candidate['V0']:g}, "
        f"cutoff={cutoff}, Nk={nk}"
    )
    for suffix in ("pdf", "png"):
        fig.savefig(figure_dir / f"refined_candidate_{tag}_bands.{suffix}", dpi=200)
    plt.close(fig)


def save_convergence_plot(
    figure_dir: Path,
    tag: str,
    candidate: dict[str, float | int],
    rows: list[dict[str, object]],
    metric: str,
    ylabel: str,
    filename_suffix: str,
) -> None:
    """Save one convergence plot versus Nk for each cutoff."""

    fig, ax = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
    for cutoff in sorted({int(row["cutoff"]) for row in rows}):
        subset = sorted(
            [row for row in rows if int(row["cutoff"]) == cutoff],
            key=lambda row: int(row["Nk"]),
        )
        ax.plot(
            [int(row["Nk"]) for row in subset],
            [float(row[metric]) for row in subset],
            marker="o",
            lw=1.5,
            label=f"cutoff {cutoff}",
        )
    ax.set_xlabel("Nk")
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"candidate band {candidate['band']} {ylabel}\n"
        f"m={candidate['m']:+g}, aM={candidate['aM']:g}, V0={candidate['V0']:g}"
    )
    ax.legend(frameon=False)
    for suffix in ("pdf", "png"):
        fig.savefig(figure_dir / f"refined_candidate_{tag}_{filename_suffix}.{suffix}", dpi=200)
    plt.close(fig)


def print_summary(rows: list[dict[str, object]], candidates: list[dict[str, float | int]]) -> None:
    """Print compact final summary."""

    for candidate_id, candidate in enumerate(candidates):
        subset = [row for row in rows if row["candidate_id"] == candidate_id]
        best = max(subset, key=lambda row: float(row["flatness"]))
        final = max(subset, key=lambda row: (int(row["cutoff"]), int(row["Nk"])))
        print(
            f"{candidate_tag(candidate_id, candidate)} best F={best['flatness']:.6e} "
            f"at cutoff={best['cutoff']} Nk={best['Nk']}; "
            f"largest setting W={final['bandwidth']:.6e} Delta={final['gap']:.6e} "
            f"F={final['flatness']:.6e}",
            flush=True,
        )


def main() -> None:
    """Run candidate refinement and write outputs."""

    args = parse_args()
    candidates = load_candidates(args.candidates_file)
    paths = output_paths(args.output_prefix)
    rows = refine_candidates(candidates, args.nk_values, args.cutoff_values, progress=True)
    write_csv(paths["csv"], rows)
    write_hdf5(paths["h5"], rows, candidates, args.nk_values, args.cutoff_values)
    write_summary(paths["summary"], rows, candidates)
    generate_figures(paths["figure_dir"], rows, candidates, args.nk_values, args.cutoff_values)
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['summary']}")
    print_summary(rows, candidates)


if __name__ == "__main__":
    main()
