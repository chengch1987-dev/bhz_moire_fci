# Lattice-QWZ Supercell FCI Candidate Decision Summary

This note summarizes the lattice-QWZ supercell toy-model workflow and the final one-band Chern-miniband candidate selection. It is a toy-model decision report, not an experimental continuum-BHZ claim.

## 1. Model

The spin-up lattice QWZ Hamiltonian is

```text
h(k) = sin(kx) sigma_x + sin(ky) sigma_y
     + (m + cos(kx) + cos(ky)) sigma_z .
```

The scalar superlattice potential used in the toy model is

```text
V_SL(r) = 2 V0 [cos(Gx x) + cos(Gy y)] .
```

For an integer supercell of period `aM`, the exact commensurate solver folds the lattice Brillouin zone into the reduced Brillouin zone with reciprocal periods

```text
b1 = (2 pi / aM, 0),   b2 = (0, 2 pi / aM).
```

The folded basis states are `|k + (2 pi/aM)(n1,n2), alpha>`, with `n1,n2 = 0,...,aM-1` and QWZ orbital index `alpha`. The spin-up QWZ supercell therefore has `2 aM^2` minibands. A full spin-conserved BHZ model would have `4 aM^2` minibands: spin-up and spin-down QWZ-like blocks forming opposite-Chern, time-reversal-related pairs when the scalar potential preserves spin.

At the reduced-zone boundary, the folded basis is sewn by cyclic permutations of the folded indices. The Chern calculation therefore uses sewn FHS boundary links: `Sx` maps `n1 -> n1+1 mod aM`, and `Sy` maps `n2 -> n2+1 mod aM`.

## 2. Numerical Pipeline

The toy workflow proceeded in stages:

1. Validated the QWZ Hamiltonian, flattened QWZ Hamiltonian, projectors, and FHS Chern phase diagram.
2. Validated spin-conserved BHZ blocks: Hermiticity, time-reversal relation, opposite spin Chern numbers, and zero total charge Chern number.
3. Built cutoff plane-wave miniband tests for early moire-style calculations.
4. Implemented the exact integer-supercell solver for commensurate QWZ folding.
5. Ran flatness scans of exact supercell minibands.
6. Added sewn FHS Chern-number diagnostics for folded supercell minibands.
7. Added projector-based quantum-geometry diagnostics: Berry curvature, `Tr g`, and `T = Tr g - |Omega|`.
8. Validated candidate convergence at higher `Nk`.
9. Performed local Chern-geometry refinement around the best balanced regions.

## 3. Main Physical Findings

Flatness alone was not a useful topological selection rule. The most machine-flat isolated minibands were usually `C=0` trivial localized minibands. These are not one-band FCI candidates because a fractional Chern insulator needs a nonzero isolated band Chern number.

Isolated `C=+/-1` minibands do exist in the exact supercell QWZ toy model, but they are less flat than the deepest localized trivial minibands. The best initial balanced candidate was

```text
m = -1.25, aM = 7, V0 = 0.8, band = 73, C = +1 .
```

The refined local search found a better balanced pair at

```text
m = -1.3, aM = 8, V0 = 0.85 .
```

The final recommended `C=+1` active band is band 83. Its spectral mirror partner is band 44 with `C=-1`. At high resolution, bands 44 and 83 have identical bandwidth, indirect gap, flatness, Berry-curvature relative fluctuation, and normalized geometry diagnostics. Their Berry curvature maps have opposite signs, and their energies are related by an approximate particle-hole/spectral mirror symmetry to numerical precision.

Band 83 is recommended when the one-band benchmark should use the `C=+1` convention. Band 44 is equally valid as the corresponding `C=-1` benchmark.

## 4. Final Recommended Toy-Model Candidate

High-resolution validation used `Nk = 31, 41, 51, 61`. The final decision uses the `Nk=61` values.

| role | m | aM | V0 | band | C | W | Delta | Delta/W | relOmega | mean_T/abs(meanOmega) | max_T/abs(meanOmega) | score_geometry_first |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| final active band | -1.3 | 8 | 0.85 | 83 | +1 | 1.075260e-02 | 6.184494e-02 | 5.75163 | 0.27072 | 0.242171 | 0.28936 | 1.94875 |
| mirror partner | -1.3 | 8 | 0.85 | 44 | -1 | 1.075260e-02 | 6.184494e-02 | 5.75163 | 0.27072 | 0.242171 | 0.28936 | 1.94875 |

## 5. Comparison Tables

### Key Candidates

| candidate | m | aM | V0 | band | C | Delta/W | relOmega | mean_T/abs(meanOmega) | score_strict | score_geometry_first | comment |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| final | -1.3 | 8 | 0.85 | 83 | +1 | 5.75163 | 0.27072 | 0.242171 | 2.86754 | 1.94875 | best balanced high-resolution choice |
| mirror | -1.3 | 8 | 0.85 | 44 | -1 | 5.75163 | 0.27072 | 0.242171 | 2.86754 | 1.94875 | opposite-Chern partner |
| previous baseline | -1.25 | 7 | 0.8 | 73 | +1 | 5.45142 | 0.31260 | 0.177675 | 2.68670 | 1.75255 | lower ideal violation, lower final score |
| high-flatness, geometry-poor | -0.75 | 9 | 0.9 | 30 | -1 | 26.6541 | 2.53875 | 0.380904 | 1.54135 | 0.52258 | very flat, poor Berry uniformity |

### High-Resolution Ranking by Delta/W

| rank | candidate | C | Delta/W | relOmega | mean_T/abs(meanOmega) | score_geometry_first |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `m=-1.1,aM=8,V0=0.8,b44` | -1 | 9.15663 | 0.55403 | 0.33856 | 1.53932 |
| 2 | `m=-1.1,aM=8,V0=0.8,b83` | +1 | 9.15663 | 0.55403 | 0.33856 | 1.53932 |
| 3 | `m=-1.0,aM=8,V0=0.7,b45` | +1 | 6.63923 | 0.66107 | 0.34045 | 0.91852 |
| 4 | `m=-1.3,aM=8,V0=0.85,b83` | +1 | 5.75163 | 0.27072 | 0.24217 | 1.94875 |
| 5 | `m=-1.3,aM=8,V0=0.85,b44` | -1 | 5.75163 | 0.27072 | 0.24217 | 1.94875 |
| 6 | `m=-1.25,aM=7,V0=0.8,b73` | +1 | 5.45142 | 0.31260 | 0.17768 | 1.75255 |

### High-Resolution Ranking by relOmega

| rank | candidate | C | Delta/W | relOmega | mean_T/abs(meanOmega) | score_geometry_first |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `m=-1.3,aM=8,V0=0.85,b83` | +1 | 5.75163 | 0.27072 | 0.24217 | 1.94875 |
| 2 | `m=-1.3,aM=8,V0=0.85,b44` | -1 | 5.75163 | 0.27072 | 0.24217 | 1.94875 |
| 3 | `m=-1.25,aM=7,V0=0.8,b73` | +1 | 5.45142 | 0.31260 | 0.17768 | 1.75255 |
| 4 | `m=-1.1,aM=8,V0=0.8,b44` | -1 | 9.15663 | 0.55403 | 0.33856 | 1.53932 |
| 5 | `m=-1.1,aM=8,V0=0.8,b83` | +1 | 9.15663 | 0.55403 | 0.33856 | 1.53932 |
| 6 | `m=-1.0,aM=8,V0=0.7,b45` | +1 | 6.63923 | 0.66107 | 0.34045 | 0.91852 |

### High-Resolution Ranking by score_strict

| rank | candidate | C | Delta/W | relOmega | mean_T/abs(meanOmega) | score_strict |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `m=-1.3,aM=8,V0=0.85,b83` | +1 | 5.75163 | 0.27072 | 0.24217 | 2.86754 |
| 2 | `m=-1.3,aM=8,V0=0.85,b44` | -1 | 5.75163 | 0.27072 | 0.24217 | 2.86754 |
| 3 | `m=-1.1,aM=8,V0=0.8,b44` | -1 | 9.15663 | 0.55403 | 0.33856 | 2.83254 |
| 4 | `m=-1.1,aM=8,V0=0.8,b83` | +1 | 9.15663 | 0.55403 | 0.33856 | 2.83254 |
| 5 | `m=-1.25,aM=7,V0=0.8,b73` | +1 | 5.45142 | 0.31260 | 0.17768 | 2.68670 |
| 6 | `m=-1.0,aM=8,V0=0.7,b45` | +1 | 6.63923 | 0.66107 | 0.34045 | 1.79510 |

### High-Resolution Ranking by score_geometry_first

| rank | candidate | C | Delta/W | relOmega | mean_T/abs(meanOmega) | score_geometry_first |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `m=-1.3,aM=8,V0=0.85,b83` | +1 | 5.75163 | 0.27072 | 0.24217 | 1.94875 |
| 2 | `m=-1.3,aM=8,V0=0.85,b44` | -1 | 5.75163 | 0.27072 | 0.24217 | 1.94875 |
| 3 | `m=-1.25,aM=7,V0=0.8,b73` | +1 | 5.45142 | 0.31260 | 0.17768 | 1.75255 |
| 4 | `m=-1.1,aM=8,V0=0.8,b44` | -1 | 9.15663 | 0.55403 | 0.33856 | 1.53932 |
| 5 | `m=-1.1,aM=8,V0=0.8,b83` | +1 | 9.15663 | 0.55403 | 0.33856 | 1.53932 |
| 6 | `m=-1.0,aM=8,V0=0.7,b45` | +1 | 6.63923 | 0.66107 | 0.34045 | 0.91852 |

### Local-Search Ranking Context

The local Chern-geometry search evaluated 3844 isolated `C=+/-1` screened candidates and 282 candidates with full geometry. The best local-search `score_geometry_first` was the final pair `m=-1.3,aM=8,V0=0.85,b83/b44`. At the local-search mesh, five candidates satisfied all three target filters: `Delta/W > 5`, `relOmega < 0.5`, and `mean_T/abs(meanOmega) < 0.25`.

The leading local-search entries by `score_geometry_first` were:

| rank | candidate | C | Delta/W | relOmega | mean_T/abs(meanOmega) | score_geometry_first |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `m=-1.3,aM=8,V0=0.85,b83` | +1 | 5.76815 | 0.27094 | 0.23669 | 1.96188 |
| 2 | `m=-1.3,aM=8,V0=0.85,b44` | -1 | 5.76815 | 0.27094 | 0.23669 | 1.96188 |
| 3 | `m=-1.25,aM=7,V0=0.8,b73` | +1 | 5.50182 | 0.31188 | 0.17270 | 1.77943 |
| 4 | `m=-1.35,aM=8,V0=0.85,b83` | +1 | 4.92482 | 0.28816 | 0.24424 | 1.59294 |
| 5 | `m=-1.35,aM=8,V0=0.85,b44` | -1 | 4.92482 | 0.28816 | 0.24424 | 1.59294 |

## 6. Figure Index

No binary images are embedded here. The most relevant generated figures are:

### Final Candidate Cards

- `figures/single_particle/new_best_candidate_card_mm1p3_aM8_V00p85_band83.pdf`
- `figures/single_particle/new_best_candidate_card_mm1p3_aM8_V00p85_band83.png`
- `figures/single_particle/new_best_candidate_card_mm1p3_aM8_V00p85_band44.pdf`
- `figures/single_particle/new_best_candidate_card_mm1p3_aM8_V00p85_band44.png`

These cards contain the highlighted band plot, Berry-curvature heatmap, Berry-curvature histogram, `Tr g` heatmap, `T = Tr g - |Omega|` heatmap, and numerical diagnostic panel for the final candidate and mirror partner.

### High-Resolution Convergence

- `figures/single_particle/new_best_flatness_convergence.pdf`
- `figures/single_particle/new_best_flatness_convergence.png`
- `figures/single_particle/new_best_relOmega_convergence.pdf`
- `figures/single_particle/new_best_relOmega_convergence.png`
- `figures/single_particle/new_best_meanTnorm_convergence.pdf`
- `figures/single_particle/new_best_meanTnorm_convergence.png`
- `figures/single_particle/new_best_score_convergence.pdf`
- `figures/single_particle/new_best_score_convergence.png`

These show convergence from `Nk=31` to `Nk=61` for flatness, Berry-curvature relative fluctuation, normalized ideal-band violation, and the strict geometry score.

### Local-Search Figures

- `figures/single_particle/qwz_supercell_local_search_chern_geometry_flatness_vs_relOmega.pdf`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_flatness_vs_relOmega.png`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_flatness_vs_meanTnorm.pdf`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_flatness_vs_meanTnorm.png`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_score_strict_by_band.pdf`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_score_strict_by_band.png`

These show the tradeoff between flatness and geometry across retained isolated `C=+/-1` bands.

### Region A Heatmaps

- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM6_score_strict.pdf`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM6_score_strict.png`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM7_score_strict.pdf`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM7_score_strict.png`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM8_score_strict.pdf`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM8_score_strict.png`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM6_score_geometry_first.pdf`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM6_score_geometry_first.png`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM7_score_geometry_first.pdf`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM7_score_geometry_first.png`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM8_score_geometry_first.pdf`
- `figures/single_particle/qwz_supercell_local_search_chern_geometry_regionA_aM8_score_geometry_first.png`

These show where the best balanced Chern minibands occur in the local search around the baseline region.

## 7. Interpretation

Flatness alone is insufficient because deep scalar-potential minibands can become extremely narrow by localization while remaining topologically trivial. Those `C=0` bands are not FCI candidates: a one-band FCI benchmark needs an isolated active band with nonzero Chern number.

The final candidate is plausible for a toy one-band projected-interaction ED benchmark because it has:

- sewn FHS Chern number `C=+1`;
- positive indirect gap;
- `Delta/W = 5.75163` at `Nk=61`;
- moderate Berry-curvature nonuniformity, `relOmega = 0.27072`;
- moderate normalized ideal-band violation, `mean_T/abs(meanOmega) = 0.242171`.

The high band index is important. Band 83 is not a low-energy band of the spin-up supercell spectrum. A physical realization would need all lower filled bands to be inert, or the chemical potential and filling structure would need to isolate this miniband effectively. That makes this a controlled toy benchmark, not a direct experimental proposal.

The toy lattice-QWZ model is also not the final experiment-realistic continuum Cd3As2 moire BHZ model. It is valuable because it validates the exact-supercell topology, sewing, geometry, plotting, and candidate-selection machinery in a setting where the band topology is clean and controllable. It should not be used alone to claim an experimentally accessible FCI.

## 8. Final Recommendation

The lattice-QWZ supercell toy model has a plausible one-band FCI benchmark candidate:

```text
m = -1.3, aM = 8, V0 = 0.85, band = 83, C = +1 .
```

Band 44 is the corresponding `C=-1` mirror partner. A small one-band projected-interaction ED benchmark is now reasonable as a code and physics test after this toy validation. For the PRB-level project, the next scientific step after the toy benchmark is to move to the continuum experimental Cd3As2 moire BHZ model.

This toy model alone does not prove an experimentally accessible FCI.
