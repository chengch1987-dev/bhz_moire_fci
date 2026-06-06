# Lattice-QWZ Superlattice Toy FCI Benchmark

## 1. Executive Summary

This report summarizes a toy lattice-QWZ superlattice benchmark. It is not a continuum BHZ calculation and not an experimental claim.

The final active band is the spin-up QWZ superlattice miniband

- `m = -1.3`
- `aM = 8`
- `V0 = 0.85`
- `band = 83`
- `C = +1`

The mirror partner is

- `band = 44`
- `C = -1`

The exact-diagonalization target is

- `N1 x N2 = 3 x 6`
- `Ne = 6`
- `nu = 1/3`

The best interaction benchmark used a flat projected band with a Gaussian projected interaction, `alpha = 10`, and the `q = 0` term removed.

The final physical-overlap-corrected non-Abelian FHS many-body Chern number is

- `C_MB = 0.9999999999999999`

The three-state manifold remains isolated over the twist torus. An ordinary QWZ Chern band control performs substantially worse under the same finite-size ED diagnostics.

## 2. Single-Particle Candidate

The underlying QWZ Hamiltonian is

```text
h(k) = sin(kx) sigma_x + sin(ky) sigma_y
     + (m + cos(kx) + cos(ky)) sigma_z.
```

The superlattice model adds a scalar periodic potential and uses exact integer-supercell folding. A spin-up QWZ supercell with period `aM` has `2 aM^2` minibands.

The final candidate is

- `m = -1.3`
- `aM = 8`
- `V0 = 0.85`
- `band = 83`
- `C = +1`

The mirror partner is

- `band = 44`
- `C = -1`

High-resolution single-particle diagnostics for the selected band:

| Quantity | Value |
|---|---:|
| `W` | `1.075260e-02` |
| `Delta` | `6.184494e-02` |
| `Delta/W` | `5.75163` |
| `relOmega` | `0.27072` |
| `mean_T/abs(meanOmega)` | `0.242171` |
| `max_T/abs(meanOmega)` | `0.28936` |
| `score_geometry_first` | `1.94875` |

## 3. Projected ED Setup

The ED calculation uses one active band with

```text
Norb = N1 * N2.
```

The projected Hamiltonian is exported in the finite-torus orbital basis `idx = k1 + N1*k2`. The benchmark uses the flat-band option, so the one-body dispersion is removed and the interaction dominates the many-body spectrum.

The projected interaction is a Gaussian `V(q)` with `q = 0` removed. The C++ ED code uses a fixed-`Ne` fermion basis, momentum sectors, and sparse Spectra diagonalization.

For the final Chern diagnostic, the physical many-body overlaps include the twist-dependent projected-orbital correction: neighboring-twist many-body overlaps are assembled from Slater-determinant overlaps of the active-band orbitals.

## 4. Spectrum Scan

The best `3 x 6`, `Ne = 6` case from the spectrum scan is

- flat band
- Gaussian interaction
- `alpha = 10`
- `ground_manifold_width ~= 0.000505`
- `gap_after_three ~= 0.020557`
- `gap_ratio = 40.697528315123854`

The dispersive band and weaker or constant interactions are much less robust.

Artifacts:

- `figures/ed/scan_qwz_projected/scan_summary.csv`
- `figures/ed/scan_qwz_projected/scan_report.md`
- `figures/ed/scan_qwz_projected/best_3x6_3x6_Ne6_flat_gaussian_alpha10_g1.png`
- `figures/ed/scan_qwz_projected/best_3x6_3x6_Ne6_flat_gaussian_alpha10_g1.pdf`

## 5. Structure Factor

Structure-factor diagnostics for the three lowest states:

| Level | max `S(q)` | max location | mean `S(q)` |
|---:|---:|---|---:|
| 0 | `0.190882` | `q = (1,3)` | `0.069696` |
| 1 | `0.261405` | `q = (0,3)` | `0.0631921` |
| 2 | `0.262109` | `q = (0,3)` | `0.0631278` |

Some enhanced weight is present, especially near `q = (0,3)`, but not an overwhelming sharp Bragg-like peak by the simple max/mean diagnostic.

Artifacts:

- `figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_summary.txt`
- `figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_level0.png`
- `figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_level0.pdf`
- `figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_level1.png`
- `figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_level1.pdf`
- `figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_level2.png`
- `figures/ed/scan_qwz_projected/structure_factor_3x6_flat_gaussian_alpha10_level2.pdf`

## 6. Flux Insertion

Theta1 flux diagnostics:

- `min gap_after_three = 0.014844288837743691`
- `max ground_manifold_width = 0.0025857899128818307`
- `min gap_ratio = 5.740717280933282`
- endpoint return error: `2.66e-15`
- manifold isolated: `true`

Theta2 flux diagnostics:

- manifold isolated: `true`
- `min gap_ratio = 40.475071551897607`
- theta2 spectrum is nearly flat

The twist sanity diagnostic showed that theta2 genuinely changes the exported Hamiltonian, so the near-flat theta2 spectrum is not explained by theta2 being ignored.

Artifacts:

- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10/flux_spectrum_flow.png`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10/flux_spectrum_flow.pdf`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10/flux_gaps.png`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10/flux_gaps.pdf`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10/flux_gap_ratio.png`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10/flux_gap_ratio.pdf`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10_theta2/flux_spectrum_flow.png`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10_theta2/flux_spectrum_flow.pdf`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10_theta2/flux_gaps.png`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10_theta2/flux_gaps.pdf`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10_theta2/flux_gap_ratio.png`
- `figures/ed/flux_qwz_projected_3x6_flat_gaussian_alpha10_theta2/flux_gap_ratio.pdf`
- `figures/ed/twist_sanity_qwz/twist_sanity_report.md`

## 7. Standard-QWZ Control

The ordinary QWZ control uses

- `m = -1.0`
- lower band
- FHS Chern number `C = -0.9999999999999986`

The best standard-QWZ `3 x 6` case is

- flat Gaussian interaction
- `alpha = 1`
- `q_length_scale = 8`
- `gap_ratio = 3.6030799812799024`
- `ground_manifold_width = 0.00069859527286719736`
- `gap_after_three = 0.0025170946426845697`

The requested `alpha = 10`, `q_length_scale = 8` control has

- `gap_ratio = 2.9171199671616748`

Best standard-QWZ flux diagnostics:

- theta1 min gap ratio: `0.16439356833274757`
- theta2 min gap ratio: `3.105873185518594`

Requested `alpha = 10`, `q_length_scale = 8` flux diagnostics:

- theta1 min gap ratio: `0.13200715933659407`
- theta2 min gap ratio: `2.8961376111776183`

Conclusion: ordinary QWZ has `|C| = 1` but performs much worse than the superlattice miniband under the same finite-size ED diagnostics.

Artifacts:

- `figures/ed/control_standard_qwz/superlattice_vs_standard_qwz_report.md`
- `figures/ed/control_standard_qwz/scan_summary.csv`
- `figures/ed/control_standard_qwz/scan_report.md`

## 8. Many-Body Chern Number

The coefficient-basis non-Abelian FHS Chern number was approximately zero:

- `C_coeff ~= -3.53e-17`

This is not the physical invariant because the projected one-particle orbitals depend on twist. The physical-overlap-corrected non-Abelian FHS Chern number uses Slater-determinant orbital overlaps between neighboring twist points.

Physical result on the `Ntheta = 5` twist grid:

- `C_MB = 0.9999999999999999`
- nearest integer: `1`
- deviation: `1.1102230246251565e-16`
- `min_abs_link_det = 0.85206581441904095`
- `max_abs_plaquette_phase = 0.25206930824107476`
- `min gap_after_three = 0.015025873596887784`
- `max ground_manifold_width = 0.0025534420548865011`
- `min gap_ratio = 5.8847186595351033`
- manifold isolated over twist torus: `true`

The physical orbital-overlap correction is essential.

Artifacts:

- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_report.md`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_plaquette_phase.png`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_plaquette_phase.pdf`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_link_det_hist.png`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_link_det_hist.pdf`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_gap_after_three.png`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_gap_after_three.pdf`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_ground_width.png`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_ground_width.pdf`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_gap_ratio.png`
- `figures/ed/manybody_chern_qwz_projected_3x6_flat_gaussian_alpha10/chern_Ntheta5_physical_gap_ratio.pdf`

## 9. Final Conclusion

The lattice-QWZ superlattice toy model provides a strong finite-size FCI benchmark. It is stronger than ordinary QWZ under the tested diagnostics.

The benchmark validates the full computational pipeline:

- single-particle Chern-band search
- geometry diagnostics
- projected interaction export
- C++ ED
- flux insertion
- structure factor
- physical-overlap many-body Chern number

It is still not continuum BHZ and not an experimental claim. The next scientific step should be continuum moire BHZ. An optional intermediate step is spinful lattice-BHZ / FTI, but it is more expensive and less urgent than continuum BHZ.

## 10. Compact Final Table

The compact final summary table is written to

- `figures/ed/qwz_toy_fci_final_summary_table.txt`
