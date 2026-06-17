# Optional PETSc/SLEPc Smoke Test

PETSc/SLEPc support is optional and disabled by default. The current SLEPc
integration is only a backend smoke test for sparse storage/eigensolver setup;
it is not connected to ED Hamiltonian construction, matrix-free matvecs,
spinful interactions, flux insertion, or response calculations.
The smoke test uses a local sequential AIJ matrix; distributed matrices and
matrix-free `MatShell` operators are intentionally left for later steps.

The standard build does not require PETSc or SLEPc:

```sh
cmake -S ed_cpp -B ed_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ed_cpp/build -j
ctest --test-dir ed_cpp/build --output-on-failure
```

To enable the SLEPc smoke test, set the PETSc/SLEPc environment first:

```sh
source ~/env/petsc-slepc-complex-int64.sh
```

The environment should define:

```sh
PETSC_DIR
PETSC_ARCH
SLEPC_DIR
```

Then configure with:

```sh
cmake -S ed_cpp -B ed_cpp/build-slepc \
  -DUSE_SLEPC=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build ed_cpp/build-slepc -j
ctest --test-dir ed_cpp/build-slepc --output-on-failure
```

When `USE_SLEPC=ON`, CMake first tries `pkg-config` packages `PETSc` and
`SLEPc`. If those are unavailable, it falls back to headers and libraries under
`$PETSC_DIR/$PETSC_ARCH` and `$SLEPC_DIR/$PETSC_ARCH`.

The smoke test solves the tiny complex Hermitian matrix

```text
[ 1   i ]
[ -i  2 ]
```

and checks its eigenvalues against `(3 +/- sqrt(5))/2`. It also prints
`sizeof(PetscInt)` and `sizeof(PetscScalar)` so the user can confirm whether
the active installation is the intended complex, 64-bit-index build.

## SLEPc Step 1: ED matrix adapter

Step 1 adds an optional adapter from the existing ED sparse matrix builder to a
sequential PETSc `Mat`. Hamiltonian generation is still done by the existing
C++ ED code: basis construction, fermion signs, and matrix-element generation
remain outside PETSc/SLEPc. This step only copies an already-built
`SparseMatrixBuilder` into PETSc storage and uses SLEPc `EPS` to compute
Hermitian eigenvalues.

The adapter is built only when `USE_SLEPC=ON`. The normal build remains
PETSc/SLEPc-free.

Example normal build:

```sh
cmake --build ed_cpp/build -j
cd ed_cpp/build && ctest --output-on-failure
```

Example SLEPc build:

```sh
source ~/env/petsc-slepc-complex-int64.sh

cmake -S ed_cpp -B ed_cpp/build-slepc \
  -DUSE_SLEPC=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build ed_cpp/build-slepc -j
cd ed_cpp/build-slepc && ctest --output-on-failure
```

The `test_slepc_ed_matrix_adapter` test checks two paths:

- a known sparse complex Hermitian 2x2 matrix with eigenvalues
  `(3 +/- sqrt(5))/2`;
- one small spinless ED sector, where the existing ED builder constructs the
  sparse Hamiltonian and SLEPc eigenvalues are compared against the existing
  dense Eigen solver.

This step does not add PETSc-native matrix-element generation, matrix-free
matvecs, interspin interactions, lambda scans, flux insertion, or large physics
calculations.
