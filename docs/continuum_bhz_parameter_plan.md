# Continuum BHZ Parameter Plan

This document records the continuum single-particle conventions used by the
Option B plane-wave BHZ code. It is a setup note for future physically motivated
parameter scans, not a material claim.

## One-Spin-Block Hamiltonian

The continuum BHZ model implemented in `src/bhzmoire/continuum_bhz.py` uses one
spin block,

```text
h(k) = epsilon(k) sigma_0
     + A kx sigma_x
     + A ky sigma_y
     + (M - B k^2) sigma_z
```

with

```text
epsilon(k) = C - D k^2
k^2 = kx^2 + ky^2
```

The current continuum plane-wave solver applies a scalar square superlattice
potential,

```text
V_SL(r) = 2 V0 [cos(G1.r) + cos(G2.r)]
```

so the only nonzero Fourier components are

```text
V_{+G1} = V_{-G1} = V0
V_{+G2} = V_{-G2} = V0
```

For square moire period `LM`,

```text
G1 = (2 pi / LM, 0)
G2 = (0, 2 pi / LM)
```

## Units

The code uses physical continuum units:

| Quantity | Unit |
| --- | --- |
| `kx`, `ky`, `G1`, `G2` | `1/nm` |
| energy eigenvalues | `meV` |
| `A` | `meV nm` |
| `B`, `D` | `meV nm^2` |
| `M`, `C`, `V0` | `meV` |
| `LM` | `nm` |

## Parameter Presets

Presets are defined in `src/bhzmoire/continuum_params.py`.

The currently available preset is:

- `placeholder_validation`: internal code-validation parameters used to test
  the plane-wave, topology, and geometry pipelines.

This preset is not fitted to a material and should not be used as evidence for
a physical continuum-BHZ FCI candidate.

Future literature/material presets should be added only with:

- a source reference;
- explicit units;
- documented sign conventions for `A`, `B`, `D`, `M`, and `C`;
- any required unit conversion;
- a note about which spin block is represented.

## Current Scope

The continuum code at this stage is single-particle only. It includes:

- one-spin-block continuum BHZ Hamiltonian;
- square scalar superlattice plane-wave minibands;
- FHS Chern diagnostics for isolated minibands;
- projector-based Berry-curvature and quantum-metric diagnostics;
- lightweight parameter-grid and convergence scan scripts.

It does not include projected interactions, exact diagonalization, many-body
Chern number, spinful FTI physics, or a production material claim.
