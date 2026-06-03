# Agent instructions for this repository

## Scope

This repository is a physics/numerics project for QWZ, BHZ, and moiré BHZ models as possible fractional-topology platforms.

Follow these instructions for all code changes.

## General rules

- Do not edit files outside this repository.
- Do not install packages unless explicitly asked.
- Do not implement future stages unless the user asks.
- Keep code modular and testable.
- Prefer clear numerical conventions over clever abstractions.
- Every generated figure must come from a reproducible script.
- Save generated numerical data under `data/processed/`.
- Save generated figures under `figures/`.
- Run `pytest` before reporting completion.
- In the final summary, list files changed, tests run, generated figures, and key numerical outputs.

## Python environment

Use the existing virtual environment. The expected packages are:

- numpy
- scipy
- matplotlib
- h5py
- pytest
- tqdm

Do not add new dependencies unless necessary.

## Project stages

Work in this order:

1. QWZ model and spectral flattening.
2. Spin-conserved BHZ as two time-reversed QWZ blocks.
3. Superlattice/moiré reciprocal lattice utilities.
4. Noninteracting moiré BHZ miniband solver.
5. Single-particle topology and geometry diagnostics.
6. Projected interactions.
7. ED.
8. Optional orbital-space fDMRG.

Do not skip stages.

## Physics conventions

The QWZ Hamiltonian is

h(k) = sin(kx) sigma_x + sin(ky) sigma_y + (m + cos(kx) + cos(ky)) sigma_z.

The flattened QWZ Hamiltonian is

h_flat(k) = h(k) / |d(k)|.

The BHZ Hamiltonian is block diagonal:

H_BHZ(k) = diag[h_up(k), h_down(k)]

with

h_down(k) = h_up^*(-kx, -ky).

For topology validation, use the Fukui-Hatsugai-Suzuki lattice Chern number method.

For the QWZ lower band, require:
- m = -3 gives C = 0
- m = -1 gives |C| = 1
- m = +1 gives |C| = 1 with the opposite sign of m = -1
- m = +3 gives C = 0

The sign convention is allowed to differ, but the absolute values and sign reversal must hold.

## Testing requirements

Add or update pytest tests for every implemented module.

Minimum tests for QWZ:
- Hamiltonian Hermiticity.
- Flattened Hamiltonian eigenvalues are approximately -1 and +1.
- Lower-band projector is Hermitian and idempotent.
- Chern numbers match the expected QWZ phase diagram up to sign convention.

Minimum tests for BHZ:
- Full Hamiltonian Hermiticity.
- Time-reversal relation.
- Spin-up and spin-down Chern numbers are opposite.
- Total charge Chern number is zero.
- Flattened BHZ bands are ±1 per block.

## Plotting requirements

Use matplotlib only.

Save each plot as both `.pdf` and `.png`.

Do not use notebooks as the only way to generate figures. Notebooks may be used for exploration, but scripts must reproduce final figures.

