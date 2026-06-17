#include <slepceps.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>

int main(int argc, char** argv) {
    SlepcInitialize(&argc, &argv, nullptr, nullptr);

    PetscPrintf(PETSC_COMM_WORLD, "sizeof(PetscInt)=%zu\n", sizeof(PetscInt));
    PetscPrintf(PETSC_COMM_WORLD, "sizeof(PetscScalar)=%zu\n", sizeof(PetscScalar));
    if (sizeof(PetscInt) != 8) {
        PetscPrintf(PETSC_COMM_WORLD, "warning: PetscInt is not 64-bit in this build\n");
    }
    if (sizeof(PetscScalar) != 16) {
        PetscPrintf(PETSC_COMM_WORLD, "warning: PetscScalar is not complex double-sized in this build\n");
    }

#if !defined(PETSC_USE_COMPLEX)
    PetscPrintf(PETSC_COMM_WORLD, "SLEPc smoke test requires a complex PETSc/SLEPc build\n");
    SlepcFinalize();
    return 1;
#else
    Mat H;
    MatCreateSeqAIJ(PETSC_COMM_SELF, 2, 2, 2, nullptr, &H);

    const PetscInt row0 = 0;
    const PetscInt row1 = 1;
    const PetscInt col0 = 0;
    const PetscInt col1 = 1;
    const PetscScalar h00 = PetscScalar{1.0};
    const PetscScalar h01 = PETSC_i;
    const PetscScalar h10 = -PETSC_i;
    const PetscScalar h11 = PetscScalar{2.0};
    MatSetValue(H, row0, col0, h00, INSERT_VALUES);
    MatSetValue(H, row0, col1, h01, INSERT_VALUES);
    MatSetValue(H, row1, col0, h10, INSERT_VALUES);
    MatSetValue(H, row1, col1, h11, INSERT_VALUES);
    MatAssemblyBegin(H, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(H, MAT_FINAL_ASSEMBLY);
    MatSetOption(H, MAT_HERMITIAN, PETSC_TRUE);

    EPS eps;
    EPSCreate(PETSC_COMM_SELF, &eps);
    EPSSetOperators(eps, H, nullptr);
    EPSSetProblemType(eps, EPS_HEP);
    EPSSetWhichEigenpairs(eps, EPS_SMALLEST_REAL);
    EPSSetDimensions(eps, 2, PETSC_DECIDE, PETSC_DECIDE);
    EPSSetTolerances(eps, 1e-12, 1000);
    EPSSetFromOptions(eps);
    EPSSolve(eps);

    PetscInt nconv = 0;
    EPSGetConverged(eps, &nconv);
    if (nconv < 2) {
        PetscPrintf(PETSC_COMM_WORLD, "SLEPc smoke test converged only %d eigenpairs\n", static_cast<int>(nconv));
        EPSDestroy(&eps);
        MatDestroy(&H);
        SlepcFinalize();
        return 1;
    }

    std::array<double, 2> computed{};
    double max_residual_error = 0.0;
    for (PetscInt i = 0; i < 2; ++i) {
        PetscScalar kr = 0.0;
        PetscScalar ki = 0.0;
        EPSGetEigenpair(eps, i, &kr, &ki, nullptr, nullptr);
        computed[static_cast<size_t>(i)] = static_cast<double>(PetscRealPart(kr));

        PetscReal residual_error = 0.0;
        EPSComputeError(eps, i, EPS_ERROR_ABSOLUTE, &residual_error);
        max_residual_error = std::max(max_residual_error, static_cast<double>(residual_error));
    }
    std::sort(computed.begin(), computed.end());

    const std::array<double, 2> expected = {
        (3.0 - std::sqrt(5.0)) / 2.0,
        (3.0 + std::sqrt(5.0)) / 2.0,
    };
    double max_error = 0.0;
    for (size_t i = 0; i < computed.size(); ++i) {
        max_error = std::max(max_error, std::abs(computed[i] - expected[i]));
    }

    PetscPrintf(PETSC_COMM_WORLD, "slepc_smoke_eigenvalue_0=%.17g\n", computed[0]);
    PetscPrintf(PETSC_COMM_WORLD, "slepc_smoke_eigenvalue_1=%.17g\n", computed[1]);
    PetscPrintf(PETSC_COMM_WORLD, "slepc_smoke_max_eigenvalue_error=%.17g\n", max_error);
    PetscPrintf(PETSC_COMM_WORLD, "slepc_smoke_max_residual_error=%.17g\n", max_residual_error);

    EPSDestroy(&eps);
    MatDestroy(&H);
    SlepcFinalize();

    return max_error < 1e-10 && max_residual_error < 1e-10 ? 0 : 1;
#endif
}
