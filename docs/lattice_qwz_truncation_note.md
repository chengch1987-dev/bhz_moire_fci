# Lattice QWZ/BHZ Superlattice Truncation Note

The current cutoff plane-wave solver and an exact commensurate supercell solver
are not the same approximation for lattice QWZ/BHZ blocks.

In the cutoff plane-wave treatment, the basis contains momenta `k + G` with
integer reciprocal indices inside a finite square cutoff. This is a truncated
embedding of lattice-periodic QWZ/BHZ Bloch blocks. Because the QWZ Hamiltonian
is periodic under the microscopic reciprocal lattice, increasing the cutoff can
add folded copies of states that are physically equivalent in an exact
commensurate supercell. Very large flatness ratios at small cutoff can therefore
come from basis truncation rather than a converged miniband.

For integer `aM`, exact commensurate folding uses the finite set of folded
momenta

```text
k + (2 pi / aM) (n1, n2),    n1,n2 = 0,...,aM-1.
```

The scalar potential `2 V0 [cos(G1.r) + cos(G2.r)]` couples neighboring folded
indices by `+/-1` in either direction with periodic boundary conditions. This
keeps exactly `2 aM^2` spin-up QWZ states and avoids arbitrary reciprocal
cutoff artifacts for integer supercells.

Before topology calculations, candidate minibands should be checked against
this exact folding or against substantially larger cutoffs.
