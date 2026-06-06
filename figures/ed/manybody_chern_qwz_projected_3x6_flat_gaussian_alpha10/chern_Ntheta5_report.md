# Many-Body Non-Abelian Chern Diagnostic

This is a coefficient-basis non-Abelian Chern calculation using the fixed occupation-label ED basis. It does not yet include a separate correction for twist-dependent single-particle orbital overlaps.

## Parameters

- N1=3, N2=6, Ne=6
- Ntheta=5
- manifold_size=3
- num_eigs_per_sector=10, ncv=40, max_iter=3000, tol=1e-10

## Chern Diagnostic

- computed Chern number: -3.5339496460705743e-17
- nearest integer: 0
- deviation from nearest integer: 3.5339496460705743e-17
- min_abs_link_det: 1.2435268579804629e-05
- max_abs_plaquette_phase: 3.1071091221198817
- minimum gap_after_three: 0.015025873596887784
- maximum ground_manifold_width: 0.0025534420548865011
- minimum gap_ratio: 5.8847186595351033
- three-state manifold isolated over twist torus: true

No entanglement spectrum, PETSc/SLEPc backend, continuum BHZ calculation, or final FCI claim was added.
