# QWZ/BHZ Superlattice Project Summary With Figures

This is a documentation-only status summary before moving to the spinful
lattice-BHZ extension. It uses existing reports, figures, and processed data.
No new physics calculations are part of this summary.

## 1. Executive Summary

The project is currently best framed as a toy-model study of
superlattice-engineered lattice QWZ/BHZ fractional topology.

The completed spinless lattice-QWZ superlattice benchmark is strong: it has an
isolated `C=+1` miniband, robust finite-size projected-ED diagnostics at
`nu=1/3`, and a physical-overlap-corrected non-Abelian many-body Chern number
equal to one within numerical precision.

The continuum BHZ implementation is useful as a benchmark and reference. It
contains a one-spin-block plane-wave solver, topology and geometry diagnostics,
and square/triangular moire potentials. However, the continuum BHZ direction is
not currently the main novelty direction because related real-material FCI
physics, especially for triangular Cd3As2, has already been studied in the
literature.

The next main physics direction should be the spinful lattice-BHZ / FTI-like
extension. This builds directly on the validated QWZ superlattice pipeline while
asking a new many-body question: whether a nine-state time-reversal-paired
fractional manifold survives interspin density-density interaction.

![Composite project summary sheet](../figures/summary/qwz_bhz_project_summary_sheet.png)

Composite sheet:
[`png`](../figures/summary/qwz_bhz_project_summary_sheet.png),
[`pdf`](../figures/summary/qwz_bhz_project_summary_sheet.pdf).

## 2. Completed Spinless Lattice-QWZ Superlattice FCI Result

The spinless lattice-QWZ model uses

```text
h_QWZ(k) = sin(kx) sigma_x + sin(ky) sigma_y
         + (m + cos(kx) + cos(ky)) sigma_z .
```

The toy superlattice adds a scalar periodic potential. The final active
miniband candidate is

```text
m = -1.3
aM = 8
V0 = 0.85
band = 83
C = +1
```

The ED benchmark uses

```text
N1 x N2 = 3 x 6
Ne = 6
nu = 1/3
flat band
Gaussian projected interaction alpha = 10
```

The main many-body result is the physical-overlap non-Abelian many-body Chern
number

```text
C_MB = 0.9999999999999999
min_abs_link_det = 0.85206581441904095
max_abs_plaquette_phase = 0.25206930824107476
min gap_after_three = 0.015025873596887784
max ground_manifold_width = 0.0025534420548865011
min gap_ratio = 5.8847186595351033
manifold isolated over twist torus = true
```

The coefficient-basis Chern number was approximately zero, so the
twist-dependent physical orbital-overlap correction is essential. The physical
many-body overlaps are assembled from Slater-determinant overlaps of the active
band orbitals at neighboring twists.

Single-particle final candidate:

![QWZ superlattice final candidate card](../figures/single_particle/new_best_candidate_card_mm1p3_aM8_V00p85_band83.png)

PDF:
[`figures/single_particle/new_best_candidate_card_mm1p3_aM8_V00p85_band83.pdf`](../figures/single_particle/new_best_candidate_card_mm1p3_aM8_V00p85_band83.pdf)

Best projected-ED spectrum:

![Best 3x6 projected ED spectrum](../figures/ed/scan_qwz_projected/best_3x6_3x6_Ne6_flat_gaussian_alpha10_g1.png)

PDF:
[`figures/ed/scan_qwz_projected/best_3x6_3x6_Ne6_flat_gaussian_alpha10_g1.pdf`](../figures/ed/scan_qwz_projected/best_3x6_3x6_Ne6_flat_gaussian_alpha10_g1.pdf)

Flux insertion diagnostics:

![Theta1 flux gap ratio](../figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10/flux_gap_ratio.png)

![Theta2 flux gap ratio](../figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10_theta2/flux_gap_ratio.png)

Physical many-body Chern diagnostics:

![Physical many-body Chern plaquette phase](../figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_plaquette_phase.png)

![Physical link determinant histogram](../figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_link_det_hist.png)

![Physical gap after three](../figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_gap_after_three.png)

![Physical ground manifold width](../figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_ground_width.png)

![Physical gap ratio](../figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_gap_ratio.png)

Structure-factor diagnostics are available for the three lowest states:

- [`level 0`](../figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_level0.png)
- [`level 1`](../figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_level1.png)
- [`level 2`](../figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_level2.png)

The supporting reports are
[`docs/qwz_supercell_fci_candidate_report.md`](qwz_supercell_fci_candidate_report.md)
and
[`docs/qwz_superlattice_toy_fci_ed_report.md`](qwz_superlattice_toy_fci_ed_report.md).

## 3. Standard-QWZ Control

The ordinary QWZ control has `|C|=1`, but it gives much weaker FCI diagnostics
than the scalar-superlattice miniband.

Key control values:

```text
best standard-QWZ 3x6 gap ratio = 3.6030799812799024
theta1 flux minimum gap ratio = 0.16439356833274757
matched alpha=10 qscale=8 control gap ratio = 2.9171199671616748
matched alpha=10 qscale=8 theta1 flux minimum gap ratio = 0.13200715933659407
matched alpha=10 qscale=8 theta2 flux minimum gap ratio = 2.8961376111776183
```

Compact superlattice-versus-standard comparison:

| Diagnostic | Superlattice QWZ | Ordinary QWZ |
|---|---:|---:|
| zero-flux gap ratio | `40.7` | `3.60` |
| theta1 minimum gap ratio | `5.74` | `0.164` |
| theta2 minimum gap ratio | `40.48` | `3.11` |
| physical many-body Chern | `1` | not established / not robust |

Conclusion: the superlattice miniband is not merely a generic QWZ Chern band.
The scalar superlattice substantially improves the finite-size projected-ED
diagnostics.

Existing standard-QWZ control figure:

![Best standard-QWZ theta1 flux gap ratio](../figures/ed/control_standard_qwz/flux_best_theta1/flux_gap_ratio.png)

Additional standard-QWZ flux control:

![Best standard-QWZ theta2 flux gap ratio](../figures/ed/control_standard_qwz/flux_best_theta2/flux_gap_ratio.png)

Standard-QWZ structure-factor controls:

- [`level 0`](../figures/ed/control_standard_qwz/structure_factor_best_standard_qwz_level0.png)
- [`level 1`](../figures/ed/control_standard_qwz/structure_factor_best_standard_qwz_level1.png)
- [`level 2`](../figures/ed/control_standard_qwz/structure_factor_best_standard_qwz_level2.png)

Control reports:
[`figures/ed/control_standard_qwz/scan_report.md`](../figures/ed/control_standard_qwz/scan_report.md)
and
[`figures/ed/control_standard_qwz/superlattice_vs_standard_qwz_report.md`](../figures/ed/control_standard_qwz/superlattice_vs_standard_qwz_report.md).

## 4. Continuum BHZ Benchmark Status

The continuum BHZ work includes a one-spin-block plane-wave solver, topology
and quantum-geometry diagnostics, and both square and triangular moire
potentials.

For the Miao/Rashidi/Dai square Cd3As2 setup, isolated `|C|=1` minibands were
found. The best refined direct-gap ratio was only about

```text
direct_gap/W = 0.8607906154954712
```

This is a useful negative or moderate benchmark rather than a strong
single-particle FCI candidate.

Miao square single-point figures:

![Miao square Cd3As2 bands](../figures/single_particle/miao_square_cd3as2_single_point_bands.png)

![Miao square top-valence Berry curvature](../figures/single_particle/miao_square_cd3as2_single_point_top_valence_berry_curvature.png)

For the Tan/Reddy/Fu/Devakul triangular Cd3As2 setup, a strong single-particle
benchmark candidate was found:

```text
aM = 22 nm
V0 = 8 meV
valence-1
C = 1
W = 0.850316 meV
direct_gap = 4.8716 meV
direct_gap/W = 5.72917
Berry-curvature fluctuation = 1.16163
```

This triangular result is useful as a benchmark/reference because related
real-material FCI physics has already been studied in the literature. It should
not be presented as the main novelty unless the project goes clearly beyond
that literature.

Tan triangular figures:

![Tan triangular Cd3As2 bands](../figures/single_particle/tan_cd3as2_triangular_single_point_bands.png)

![Tan triangular top-valence Berry curvature](../figures/single_particle/tan_cd3as2_triangular_single_point_top_valence_berry_curvature.png)

The triangular placeholder figure
[`figures/single_particle/triangular_continuum_bhz_placeholder_bands.png`](../figures/single_particle/triangular_continuum_bhz_placeholder_bands.png)
exists, but should be treated only as code validation.

Continuum reports:
[`docs/miao_square_cd3as2_refined_candidates_report.md`](miao_square_cd3as2_refined_candidates_report.md),
[`docs/tan_cd3as2_triangular_refined_candidates_report.md`](tan_cd3as2_triangular_refined_candidates_report.md),
and
[`docs/tan_cd3as2_triangular_single_point_report.md`](tan_cd3as2_triangular_single_point_report.md).

## 5. Why The Next Step Is Spinful Lattice BHZ

The lattice-BHZ construction is two time-reversed QWZ-like blocks. The target
spin Chern structure is

```text
C_up = +1
C_down = -1
nu_up = nu_down = 1/3
```

In the decoupled limit, each spin sector should have a three-state FCI
manifold, giving an expected `3 x 3 = 9` state manifold.

The key nontrivial question is whether this nine-state FTI-like manifold
survives interspin density-density interaction. The natural interaction scan is

```text
V_upup = V_downdown = V(q)
V_updown = lambda V(q)
lambda: 0 -> 1
```

The physically relevant limit is approximately `lambda = 1` for a
spin-independent density-density interaction.

The first feasible system is

```text
Nphi = 12
N_up = N_down = 4
Hilbert size = binom(12,4)^2 = 245025
```

A later possible system is

```text
Nphi = 15
N_up = N_down = 5
Hilbert size ~= 9.0e6 before momentum reduction
```

This direction keeps the work in the controlled lattice-QWZ/BHZ toy setting
where the current code and diagnostics have already been validated.

## 6. Next-Step Checklist

- A. Spinful basis and momentum sectors.
- B. First spinful target: `Nphi=12`, `N_up=N_down=4`, `lambda=0` validation against two independent spinless spectra.
- C. Confirm the expected decoupled `3 x 3 = 9` manifold at `Nphi=12`.
- D. `lambda` scan from `0` to `1`.
- E. Charge and spin flux insertion.
- F. Many-body response and spin Chern diagnostics.
- G. Ordinary spinful BHZ control.

## 7. Figure Manifest

The separate figure manifest is
[`docs/qwz_bhz_superlattice_project_summary_figure_manifest.md`](qwz_bhz_superlattice_project_summary_figure_manifest.md).

It lists each figure used, what it shows, whether it is central/supporting/
optional, whether the file exists, and recommended placement. It also lists
missing useful figures instead of fabricating paths.
