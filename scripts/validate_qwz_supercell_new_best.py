"""High-resolution validation for the new best QWZ supercell candidates."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/bhzmoire_mplconfig")


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import validate_qwz_supercell_top_candidates as validation  # noqa: E402


OUTPUT_PREFIX = "qwz_supercell_new_best_validation"
DEFAULT_NK_VALUES = [31, 41, 51, 61]
DEFAULT_CANDIDATES = [
    {"m": -1.3, "aM": 8, "V0": 0.85, "band": 44},
    {"m": -1.3, "aM": 8, "V0": 0.85, "band": 83},
    {"m": -1.25, "aM": 7, "V0": 0.8, "band": 73},
    {"m": -1.1, "aM": 8, "V0": 0.8, "band": 44},
    {"m": -1.1, "aM": 8, "V0": 0.8, "band": 83},
    {"m": -1.0, "aM": 8, "V0": 0.7, "band": 45},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk-values", default=" ".join(map(str, DEFAULT_NK_VALUES)))
    parser.add_argument("--output-prefix", default=OUTPUT_PREFIX)
    parser.add_argument("--candidates-file", type=Path)
    return parser.parse_args()


def load_candidates(path: Path | None) -> list[dict[str, float | int]]:
    if path is None:
        return [candidate.copy() for candidate in DEFAULT_CANDIDATES]
    return validation.load_candidates(path)


def output_paths(output_prefix: str) -> dict[str, Path]:
    return validation.output_paths(output_prefix)


def final_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    largest_nk = max(int(row["Nk"]) for row in rows)
    return [row for row in rows if int(row["Nk"]) == largest_nk]


def band_pair_comparison(
    card_data: dict[str, dict[str, object]],
    *,
    mass: float,
    a_m: int,
    v0: float,
    band_a: int = 44,
    band_b: int = 83,
) -> dict[str, object]:
    """Return diagnostics comparing two bands at the same parameter point."""

    tag_a = validation.candidate_tag({"m": mass, "aM": a_m, "V0": v0, "band": band_a})
    tag_b = validation.candidate_tag({"m": mass, "aM": a_m, "V0": v0, "band": band_b})
    data_a = card_data[tag_a]
    data_b = card_data[tag_b]
    row_a = data_a["row"]
    row_b = data_b["row"]
    energy_a = target_energy_grid(data_a)
    energy_b = target_energy_grid(data_b)
    berry_a = data_a["result"]["berry_curvature"]
    berry_b = data_b["result"]["berry_curvature"]
    return {
        "tag_a": tag_a,
        "tag_b": tag_b,
        "both_isolated": bool(float(row_a["gap"]) > 0.0 and float(row_b["gap"]) > 0.0),
        "chern_a": int(row_a["chern_rounded"]),
        "chern_b": int(row_b["chern_rounded"]),
        "energy_mean_a": float(np.mean(energy_a)),
        "energy_mean_b": float(np.mean(energy_b)),
        "energy_bandwidth_a": float(row_a["bandwidth"]),
        "energy_bandwidth_b": float(row_b["bandwidth"]),
        "energy_center_sum_mean": float(np.mean(energy_a + energy_b)),
        "energy_center_sum_std": float(np.std(energy_a + energy_b)),
        "berry_best_relation": best_grid_relation(berry_a, berry_b),
        "score_geometry_first_a": float(row_a["score_geometry_first"]),
        "score_geometry_first_b": float(row_b["score_geometry_first"]),
        "recommended_band": band_a
        if float(row_a["score_geometry_first"]) >= float(row_b["score_geometry_first"])
        else band_b,
    }


def target_energy_grid(data: dict[str, object]) -> np.ndarray:
    mesh = data["mesh"]
    row = data["row"]
    local_band = int(row["band"]) - mesh.band_offset
    return mesh.eigenvalues[:, :, local_band]


def best_grid_relation(grid_a: np.ndarray, grid_b: np.ndarray) -> dict[str, object]:
    transforms = {
        "identity": grid_b,
        "flip_x": np.flip(grid_b, axis=0),
        "flip_y": np.flip(grid_b, axis=1),
        "flip_xy": np.flip(np.flip(grid_b, axis=0), axis=1),
        "transpose": grid_b.T,
    }
    best = {"relation": "identity", "sign": 1, "relative_error": np.inf, "correlation": np.nan}
    norm = max(float(np.linalg.norm(grid_a)), 1e-15)
    for name, transformed in transforms.items():
        for sign in (1, -1):
            error = float(np.linalg.norm(grid_a - sign * transformed) / norm)
            corr = float(np.corrcoef(grid_a.ravel(), (sign * transformed).ravel())[0, 1])
            if error < float(best["relative_error"]):
                best = {"relation": name, "sign": sign, "relative_error": error, "correlation": corr}
    return best


def write_summary(path: Path, rows: list[dict[str, object]], card_data: dict[str, dict[str, object]]) -> None:
    final = final_rows(rows)
    lines = ["Exact spin-up QWZ new-best validation.\n\n"]
    for title, key, reverse in [
        ("ranking by Delta/W", "flatness", True),
        ("ranking by relOmega", "berry_relative_std", False),
        ("ranking by mean_T/abs_mean_Omega", "mean_T_over_abs_mean_omega", False),
        ("ranking by score_strict", "score_strict", True),
        ("ranking by score_geometry_first", "score_geometry_first", True),
    ]:
        lines.append(f"[{title}]\n")
        for row in sorted(final, key=lambda item: float(item[key]), reverse=reverse):
            lines.append(validation.summary_line(row))
        lines.append("\n")

    lines.append("[band 44/83 comparisons]\n")
    for mass in (-1.3, -1.1):
        comparison = band_pair_comparison(card_data, mass=mass, a_m=8, v0=0.85 if mass == -1.3 else 0.8)
        relation = comparison["berry_best_relation"]
        lines.append(
            f"{comparison['tag_a']} vs {comparison['tag_b']}: both_isolated={comparison['both_isolated']}, "
            f"C=({comparison['chern_a']:+d},{comparison['chern_b']:+d}), "
            f"Emean=({comparison['energy_mean_a']:.6e},{comparison['energy_mean_b']:.6e}), "
            f"std(E44+E83)={comparison['energy_center_sum_std']:.6e}, "
            f"berry_relation={relation['sign']}*{relation['relation']} "
            f"relerr={relation['relative_error']:.6e} corr={relation['correlation']:.6e}, "
            f"recommended_band={comparison['recommended_band']}\n"
        )

    lines.append("\n[convergence]\n")
    for tag in sorted({str(row["tag"]) for row in rows}):
        selected = sorted([row for row in rows if str(row["tag"]) == tag], key=lambda item: int(item["Nk"]))
        first, last = selected[0], selected[-1]
        lines.append(
            f"{tag}: Nk {first['Nk']} -> {last['Nk']}, "
            f"Delta/W {float(first['flatness']):.6e} -> {float(last['flatness']):.6e}, "
            f"relOmega {float(first['berry_relative_std']):.6e} -> {float(last['berry_relative_std']):.6e}, "
            f"Tnorm {float(first['mean_T_over_abs_mean_omega']):.6e} -> {float(last['mean_T_over_abs_mean_omega']):.6e}, "
            f"score_geometry_first {float(first['score_geometry_first']):.6e} -> {float(last['score_geometry_first']):.6e}\n"
        )
    path.write_text("".join(lines), encoding="ascii")


def main() -> None:
    args = parse_args()
    nk_values = validation.parse_int_list(args.nk_values)
    paths = output_paths(args.output_prefix)
    rows, card_data = validation.run_validation(load_candidates(args.candidates_file), nk_values)
    validation.write_csv(paths["csv"], rows)
    validation.write_hdf5(paths["h5"], rows, card_data)
    write_summary(paths["summary"], rows, card_data)
    figure_paths = []
    for tag, data in card_data.items():
        figure_paths.extend(validation.make_candidate_card(paths["figure_dir"], tag, data, output_prefix="new_best"))
    figure_paths.extend(validation.make_convergence_plots(paths["figure_dir"], rows, output_prefix="new_best"))
    print(f"Wrote {paths['csv']}")
    print(f"Wrote {paths['h5']}")
    print(f"Wrote {paths['summary']}")
    for path in figure_paths:
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
