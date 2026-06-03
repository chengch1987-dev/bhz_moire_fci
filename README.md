# BHZ Moiré FCI Preliminary Project

This project builds a staged numerical pipeline for fractional topology in BHZ/QWZ-derived moiré minibands.

## Scientific goal

The long-term goal is to test whether an experiment-related moiré/superlattice BHZ model can host fractional Chern insulator (FCI) or fractional topological insulator (FTI) phases.

The workflow is:

1. Validate the QWZ Chern-insulator block.
2. Validate the spin-conserved BHZ model as two time-reversed QWZ blocks.
3. Implement a noninteracting moiré/superlattice BHZ plane-wave miniband solver.
4. Compute miniband flatness, gaps, Chern numbers, Berry curvature, and quantum metric.
5. Only if single-particle diagnostics are promising, construct projected interactions and ED Hamiltonians.

## Current stage

Preliminary single-particle validation. Do not implement interactions, form factors, ED, or fDMRG until QWZ and BHZ validations pass.

## Numerical conventions

The standard QWZ Hamiltonian is

h(k) = sin(kx) sigma_x + sin(ky) sigma_y + (m + cos(kx) + cos(ky)) sigma_z.

The spectrally flattened QWZ Hamiltonian is

h_flat(k) = h(k) / |d(k)|.

The spin-conserved BHZ model is two time-reversed QWZ blocks:

H_BHZ(k) = diag[h_up(k), h_down(k)]

with

h_down(k) = h_up^*(-kx, -ky).

## Repository structure

- `src/bhzmoire/`: source code
- `tests/`: pytest tests
- `scripts/`: reproducible scripts
- `figures/`: generated figures
- `data/`: generated numerical data
- `docs/`: project notes
- `notebooks/`: optional exploratory notebooks

## Basic commands

Activate environment:

```bash
source .venv/bin/activate
