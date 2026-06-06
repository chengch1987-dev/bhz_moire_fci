# QWZ Twist Hamiltonian Sanity Check

This checks exported projected Hamiltonian variation under twists. No many-body Chern number, standard-QWZ control, entanglement spectrum, PETSc/SLEPc backend, or FCI claim is included.

## theta1

- max |delta two-body| over nonzero twists: 0.04331371116992204
- max relative RMS delta two-body over nonzero twists: 1.3983730942234702
- max changed two-body amplitudes above 1e-12: 5508
- projected Hamiltonian changes: True

## theta2

- max |delta two-body| over nonzero twists: 0.042853685179264953
- max relative RMS delta two-body over nonzero twists: 1.3923448143600414
- max changed two-body amplitudes above 1e-12: 5508
- projected Hamiltonian changes: True

## diagonal

- max |delta two-body| over nonzero twists: 0.043575563257224954
- max relative RMS delta two-body over nonzero twists: 1.396953726725239
- max changed two-body amplitudes above 1e-12: 5508
- projected Hamiltonian changes: True

## Interpretation

- Does theta1 change the projected Hamiltonian? True
- Does theta2 change the projected Hamiltonian? True
- The near-flat theta2 spectrum is not explained by an unchanged exported Hamiltonian; the two-body matrix elements do change, so this points to spectral insensitivity within this finite projected problem.
- Does diagonal twist change the projected Hamiltonian? True. A diagonal spectral-flow scan was not run by this diagnostic.
