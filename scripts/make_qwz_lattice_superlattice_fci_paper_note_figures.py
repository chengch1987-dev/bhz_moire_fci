"""Create paper-note figures from existing QWZ superlattice diagnostics.

This script only reads existing CSV/PNG/PDF artifacts and rewrites them with
paper-style labels. It does not run any single-particle, ED, flux, or Chern
calculation.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "paper_note"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=220)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


def copy_candidate_card() -> None:
    src_png = ROOT / "figures/single_particle/new_best_candidate_card_mm1p3_aM8_V00p85_band83.png"
    src_pdf = ROOT / "figures/single_particle/new_best_candidate_card_mm1p3_aM8_V00p85_band83.pdf"
    shutil.copy2(src_png, OUT / "fig1_single_particle_candidate.png")
    shutil.copy2(src_pdf, OUT / "fig1_single_particle_candidate.pdf")


def plot_ed_spectrum() -> None:
    rows = read_rows(ROOT / "figures/ed/scan_qwz_projected/spectra/3x6_Ne6_flat_gaussian_alpha10_g1_spectrum.csv")
    data = [
        (int(r["K1"]), int(r["K2"]), int(r["level_index"]), float(r["energy"]))
        for r in rows
        if int(r["level_index"]) < 10
    ]
    e0 = min(e for _, _, _, e in data)
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    for k1, k2, level, energy in data:
        x = k1 * 6 + k2
        color = "tab:red" if energy - e0 < 0.0027 else "0.25"
        ax.scatter(x, energy - e0, marker="_", s=130, color=color, alpha=0.9, linewidths=1.5)
    ax.set_xlabel(r"momentum sector index $K_1N_2+K_2$")
    ax.set_ylabel(r"$E-E_0$")
    ax.set_title(r"$3\times 6$, $N_e=6$, flat band, Gaussian $\alpha=10$")
    ax.set_xlim(-0.6, 17.6)
    ax.set_ylim(bottom=-0.002)
    ax.grid(True, alpha=0.22)
    ax.text(
        0.02,
        0.96,
        r"$w_3=5.05\times10^{-4}$" + "\n" + r"$\Delta_3=2.06\times10^{-2}$" + "\n" + r"$R_3=40.7$",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )

    inset = ax.inset_axes([0.55, 0.50, 0.40, 0.40])
    for k1, k2, level, energy in data:
        x = k1 * 6 + k2
        if 2.7 <= x <= 3.3 and energy - e0 < 0.001:
            inset.scatter(x, energy - e0, marker="_", s=180, color="tab:red", alpha=0.95, linewidths=1.6)
    inset.set_xlim(2.82, 3.18)
    inset.set_ylim(-0.00005, 0.00062)
    inset.set_xticks([3])
    inset.set_xticklabels([r"$(0,3)$"])
    inset.set_yticks([0.0, 0.00025, 0.00050])
    inset.tick_params(labelsize=7)
    inset.set_title(r"zoom: $(K_1,K_2)=(0,3)$", fontsize=7, pad=2)
    inset.set_ylabel(r"$E-E_0$", fontsize=7, labelpad=0)
    inset.grid(True, alpha=0.2)
    save(fig, "fig2_ed_spectrum")


def plot_flux_ratios() -> None:
    specs = [
        (
            ROOT / "figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10/flux_gap_summary.csv",
            r"$\theta_1$ flux",
            "theta1",
            "fig3a_flux_theta1_gap_ratio",
        ),
        (
            ROOT / "figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10_theta2/flux_gap_summary.csv",
            r"$\theta_2$ flux",
            "theta2",
            "fig3b_flux_theta2_gap_ratio",
        ),
    ]
    for path, title, theta_key, stem in specs:
        rows = read_rows(path)
        theta = [float(r[theta_key]) / (2.0 * np.pi) for r in rows]
        ratio = [float(r["gap_ratio"]) for r in rows]
        fig, ax = plt.subplots(figsize=(5.0, 3.2), constrained_layout=True)
        ax.plot(theta, ratio, marker="o", ms=3.5, lw=1.4)
        ax.axhline(1.0, color="0.3", ls="--", lw=0.9)
        ax.set_xlabel(r"$\theta_\mu/2\pi$")
        ax.set_ylabel(r"$R_3=\Delta_3/w_3$")
        ax.set_title(title)
        ax.grid(True, alpha=0.24)
        ax.set_ylim(bottom=0)
        ax.text(
            0.04,
            0.92,
            rf"$\min R_3={min(ratio):.3f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
        )
        save(fig, stem)

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.2), sharey=True, constrained_layout=True)
    for ax, (path, title, theta_key, _) in zip(axes, specs):
        rows = read_rows(path)
        theta = [float(r[theta_key]) / (2.0 * np.pi) for r in rows]
        ratio = [float(r["gap_ratio"]) for r in rows]
        ax.plot(theta, ratio, marker="o", ms=3.5, lw=1.4)
        ax.axhline(1.0, color="0.3", ls="--", lw=0.9)
        ax.set_xlabel(r"$\theta_\mu/2\pi$")
        ax.set_title(title)
        ax.grid(True, alpha=0.24)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel(r"$R_3=\Delta_3/w_3$")
    save(fig, "fig3_flux_gap_ratios")


def plot_chern_diagnostics() -> None:
    plaquettes = read_rows(
        ROOT / "figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_plaquettes.csv"
    )
    n_i = 1 + max(int(r["i"]) for r in plaquettes)
    n_j = 1 + max(int(r["j"]) for r in plaquettes)
    phase = np.zeros((n_j, n_i))
    for r in plaquettes:
        phase[int(r["j"]), int(r["i"])] = float(r["berry_phase"])

    links = read_rows(
        ROOT / "figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_link_diagnostics.csv"
    )
    dets = [float(r["abs_det"]) for r in links]

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.2), constrained_layout=True)
    im = axes[0].imshow(phase, origin="lower", cmap="coolwarm", aspect="equal")
    axes[0].set_xlabel(r"$i$")
    axes[0].set_ylabel(r"$j$")
    axes[0].set_title(r"plaquette phase $F_{12}$")
    cb = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cb.set_label(r"$F_{12}$")

    axes[1].hist(dets, bins=12, color="tab:blue", alpha=0.85)
    axes[1].set_xlabel(r"$|\det M_\mu|$")
    axes[1].set_ylabel("count")
    axes[1].set_title(r"link determinant histogram")
    axes[1].axvline(min(dets), color="tab:red", lw=1.2, label=rf"min = {min(dets):.3f}")
    axes[1].legend(frameon=False, fontsize=8)
    save(fig, "fig4_manybody_chern")

    fig, ax = plt.subplots(figsize=(4.0, 3.4), constrained_layout=True)
    im = ax.imshow(phase, origin="lower", cmap="coolwarm", aspect="equal")
    ax.set_xlabel(r"$i$")
    ax.set_ylabel(r"$j$")
    ax.set_title(r"plaquette phase $F_{12}$")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(r"$F_{12}$")
    save(fig, "fig4a_chern_plaquette_phase")

    fig, ax = plt.subplots(figsize=(4.4, 3.2), constrained_layout=True)
    ax.hist(dets, bins=12, color="tab:blue", alpha=0.85)
    ax.set_xlabel(r"$|\det M_\mu|$")
    ax.set_ylabel("count")
    ax.set_title(r"link determinant histogram")
    ax.axvline(min(dets), color="tab:red", lw=1.2, label=rf"min = {min(dets):.3f}")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "fig4b_chern_link_det_hist")


def plot_standard_qwz_control() -> None:
    rows = read_rows(ROOT / "figures/ed/control_standard_qwz/flux_best_theta1/flux_gap_summary.csv")
    theta = [float(r["theta1"]) / (2.0 * np.pi) for r in rows]
    ratio = [float(r["gap_ratio"]) for r in rows]
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    ax.plot(theta, ratio, marker="o", ms=3.5, lw=1.4, color="tab:purple")
    ax.axhline(1.0, color="0.3", ls="--", lw=0.9)
    ax.set_xlabel(r"$\theta_1/2\pi$")
    ax.set_ylabel(r"$R_3=\Delta_3/w_3$")
    ax.set_title(r"ordinary QWZ control, $|C|=1$")
    ax.grid(True, alpha=0.24)
    ax.text(
        0.04,
        0.08,
        rf"$\min R_3={min(ratio):.3f}$",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
    )
    save(fig, "fig5_standard_qwz_control")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    copy_candidate_card()
    plot_ed_spectrum()
    plot_flux_ratios()
    plot_chern_diagnostics()
    plot_standard_qwz_control()


if __name__ == "__main__":
    main()
