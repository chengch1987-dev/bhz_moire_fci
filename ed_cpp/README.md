# C++ ED Scaffold

This directory contains a C++17 scaffold for spinless one-band momentum-space
exact diagonalization on an `N1 x N2` momentum torus.

Basis states are `uint64_t` occupation bitstrings. Orbital `i` is occupied when
bit `i` is set, with momentum orbitals indexed as

```text
idx = k1 + N1 * k2
```

The currently implemented symmetries are fixed particle number `Ne` and total
momentum sectors `(K1, K2)`.

No Hamiltonian construction, interaction projection, form factors, matrix
assembly, or diagonalization backend is implemented yet.

## Build and Test

From `ed_cpp`:

```sh
mkdir -p build
cd build
cmake ..
cmake --build .
ctest --output-on-failure
```
