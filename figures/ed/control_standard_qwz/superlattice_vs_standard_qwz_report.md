# Superlattice vs Standard QWZ Control

This is a novelty/control comparison. It does not make an FCI claim because no many-body Chern number has been computed.

## Best 3x6 Spectrum Scans

- superlattice best 3x6: 3x6 Ne=6 flat gaussian alpha=10, gap_ratio=40.697528315123854, width=0.00050512545898451222, gap=0.020557357669712117
- standard-QWZ best 3x6: 3x6 Ne=6 flat gaussian alpha=1 q_length_scale=8, gap_ratio=3.6030799812799024, width=0.00069859527286719736, gap=0.0025170946426845697

## Flux Gap Ratios

- superlattice theta1 min gap_ratio: 5.740717280933282
- superlattice theta2 min gap_ratio: 40.475071551897607
- standard-QWZ theta1 min gap_ratio: 0.13200715933659407
- standard-QWZ theta2 min gap_ratio: 2.8961376111776183

## Flux Gap/Width Details

- standard-QWZ theta1 min gap_after_three: 0.00079689910294666877, max width: 0.0077310118856666055
- standard-QWZ theta2 min gap_after_three: 0.0078232649705869406, max width: 0.0027293288277221439
- superlattice theta1 min gap_after_three: 0.014844288837743691, max width: 0.0025857899128818307
- superlattice theta2 min gap_after_three: 0.020557357669712117, max width: 0.00050825163722878486

## Assessment

- ordinary QWZ performs worse than the superlattice toy candidate by best spectrum-scan gap ratio.
- The superlattice result appears nontrivial as a toy mechanism relative to this ordinary-QWZ control, but this remains below the threshold for an FCI claim.

No many-body Chern number, entanglement spectrum, PETSc/SLEPc backend, or FCI claim was added.
