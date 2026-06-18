#include "SlepcSolver.hpp"

#include <slepceps.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

void check_petsc(PetscErrorCode ierr, const char* context) {
    if (ierr != 0) {
        throw std::runtime_error(std::string(context) + " failed with PETSc error code " + std::to_string(ierr));
    }
}

PetscInt to_petsc_int(int index, const char* label) {
    if (index < 0) {
        throw std::runtime_error(std::string(label) + " is negative");
    }
    if (static_cast<long long>(index) > static_cast<long long>(std::numeric_limits<PetscInt>::max())) {
        throw std::runtime_error(std::string(label) + " exceeds PetscInt range");
    }
    return static_cast<PetscInt>(index);
}

PetscScalar to_petsc_scalar(std::complex<double> value) {
#if defined(PETSC_USE_COMPLEX)
    return static_cast<PetscScalar>(value.real()) + static_cast<PetscScalar>(value.imag()) * PETSC_i;
#else
    if (std::abs(value.imag()) > 0.0) {
        throw std::runtime_error("complex matrix entry requires a complex PETSc build");
    }
    return static_cast<PetscScalar>(value.real());
#endif
}

Mat create_petsc_matrix_from_sparse_builder(const SparseMatrixBuilder& builder) {
    const PetscInt nrows = to_petsc_int(builder.nrows(), "matrix row dimension");
    const PetscInt ncols = to_petsc_int(builder.ncols(), "matrix column dimension");
    const auto& entries = builder.entries();

    std::vector<PetscInt> row_nnz(static_cast<size_t>(builder.nrows()), 0);
    for (const auto& entry : entries) {
        const PetscInt row = to_petsc_int(entry.row, "matrix row index");
        (void)to_petsc_int(entry.col, "matrix column index");
        ++row_nnz[static_cast<size_t>(row)];
    }

    Mat matrix = nullptr;
    check_petsc(MatCreateSeqAIJ(PETSC_COMM_SELF, nrows, ncols, 0, row_nnz.data(), &matrix), "MatCreateSeqAIJ");

    try {
        for (const auto& entry : entries) {
            const PetscInt row = to_petsc_int(entry.row, "matrix row index");
            const PetscInt col = to_petsc_int(entry.col, "matrix column index");
            const PetscScalar value = to_petsc_scalar(entry.value);
            check_petsc(MatSetValue(matrix, row, col, value, INSERT_VALUES), "MatSetValue");
        }
        check_petsc(MatAssemblyBegin(matrix, MAT_FINAL_ASSEMBLY), "MatAssemblyBegin");
        check_petsc(MatAssemblyEnd(matrix, MAT_FINAL_ASSEMBLY), "MatAssemblyEnd");
        check_petsc(MatSetOption(matrix, MAT_HERMITIAN, PETSC_TRUE), "MatSetOption(MAT_HERMITIAN)");
    } catch (...) {
        MatDestroy(&matrix);
        throw;
    }

    return matrix;
}

struct RawEigenpair {
    double eigenvalue = 0.0;
    double residual = 0.0;
    std::vector<std::complex<double>> eigenvector;
};

std::vector<RawEigenpair> solve_raw_hermitian_smallest_eigenpairs(
    const SparseMatrixBuilder& builder,
    int num_eigs,
    double tolerance,
    int max_iter,
    bool include_eigenvectors,
    int& num_converged
) {
    if (builder.nrows() != builder.ncols()) {
        throw std::invalid_argument("SLEPc Hermitian diagonalization requires a square matrix");
    }
    if (num_eigs <= 0 || tolerance < 0.0 || max_iter <= 0) {
        throw std::invalid_argument("invalid SLEPc eigensolver parameters");
    }
    if (num_eigs > builder.nrows()) {
        throw std::invalid_argument("num_eigs cannot exceed matrix dimension");
    }

    PetscBool initialized = PETSC_FALSE;
    check_petsc(PetscInitialized(&initialized), "PetscInitialized");
    if (!initialized) {
        throw std::runtime_error("SLEPc must be initialized before calling the ED matrix adapter");
    }

    Mat matrix = create_petsc_matrix_from_sparse_builder(builder);
    EPS eps = nullptr;
    Vec xr = nullptr;

    try {
        check_petsc(EPSCreate(PETSC_COMM_SELF, &eps), "EPSCreate");
        check_petsc(EPSSetOperators(eps, matrix, nullptr), "EPSSetOperators");
        check_petsc(EPSSetProblemType(eps, EPS_HEP), "EPSSetProblemType(EPS_HEP)");
        check_petsc(EPSSetWhichEigenpairs(eps, EPS_SMALLEST_REAL), "EPSSetWhichEigenpairs(EPS_SMALLEST_REAL)");
        const int ncv = std::min(builder.nrows(), std::max(num_eigs + 20, 3 * num_eigs));
        check_petsc(
            EPSSetDimensions(eps, to_petsc_int(num_eigs, "num_eigs"), to_petsc_int(ncv, "ncv"), PETSC_DECIDE),
            "EPSSetDimensions"
        );
        check_petsc(EPSSetTolerances(eps, tolerance, to_petsc_int(max_iter, "max_iter")), "EPSSetTolerances");
        check_petsc(EPSSetFromOptions(eps), "EPSSetFromOptions");
        check_petsc(EPSSolve(eps), "EPSSolve");

        PetscInt nconv = 0;
        check_petsc(EPSGetConverged(eps, &nconv), "EPSGetConverged");
        if (nconv < num_eigs) {
            throw std::runtime_error("SLEPc Hermitian eigensolver did not converge enough eigenpairs");
        }
        num_converged = static_cast<int>(nconv);

        if (include_eigenvectors) {
            check_petsc(MatCreateVecs(matrix, &xr, nullptr), "MatCreateVecs");
        }

        std::vector<RawEigenpair> eigenpairs;
        eigenpairs.reserve(static_cast<size_t>(num_eigs));
        for (PetscInt i = 0; i < to_petsc_int(num_eigs, "num_eigs"); ++i) {
            PetscScalar kr = 0.0;
            PetscScalar ki = 0.0;
            check_petsc(EPSGetEigenpair(eps, i, &kr, &ki, xr, nullptr), "EPSGetEigenpair");

            PetscReal residual = 0.0;
            check_petsc(EPSComputeError(eps, i, EPS_ERROR_ABSOLUTE, &residual), "EPSComputeError");

            RawEigenpair pair;
            pair.eigenvalue = static_cast<double>(PetscRealPart(kr));
            pair.residual = static_cast<double>(residual);
            if (include_eigenvectors) {
                const PetscScalar* values = nullptr;
                check_petsc(VecGetArrayRead(xr, &values), "VecGetArrayRead");
                pair.eigenvector.resize(static_cast<size_t>(builder.nrows()));
                for (PetscInt row = 0; row < to_petsc_int(builder.nrows(), "matrix row dimension"); ++row) {
                    pair.eigenvector[static_cast<size_t>(row)] = {
                        static_cast<double>(PetscRealPart(values[row])),
                        static_cast<double>(PetscImaginaryPart(values[row])),
                    };
                }
                check_petsc(VecRestoreArrayRead(xr, &values), "VecRestoreArrayRead");
            }
            eigenpairs.push_back(std::move(pair));
        }

        std::sort(eigenpairs.begin(), eigenpairs.end(), [](const auto& lhs, const auto& rhs) {
            return lhs.eigenvalue < rhs.eigenvalue;
        });

        if (xr != nullptr) {
            VecDestroy(&xr);
        }
        EPSDestroy(&eps);
        MatDestroy(&matrix);
        return eigenpairs;
    } catch (...) {
        if (xr != nullptr) {
            VecDestroy(&xr);
        }
        if (eps != nullptr) {
            EPSDestroy(&eps);
        }
        MatDestroy(&matrix);
        throw;
    }
}

}  // namespace

SlepcEigenResult solve_hermitian_smallest_eigenvalues_with_slepc(
    const SparseMatrixBuilder& builder,
    int num_eigs,
    double tolerance,
    int max_iter
) {
    int num_converged = 0;
    const auto eigenpairs = solve_raw_hermitian_smallest_eigenpairs(
        builder,
        num_eigs,
        tolerance,
        max_iter,
        false,
        num_converged
    );

    SlepcEigenResult result;
    result.max_residual = 0.0;
    result.num_converged = num_converged;
    result.eigenvalues.reserve(eigenpairs.size());
    for (const auto& pair : eigenpairs) {
        result.eigenvalues.push_back(pair.eigenvalue);
        result.max_residual = std::max(result.max_residual, pair.residual);
    }
    return result;
}

SlepcEigenvectorResult solve_hermitian_smallest_eigenpairs_with_slepc(
    const SparseMatrixBuilder& builder,
    int num_eigs,
    double tolerance,
    int max_iter
) {
    int num_converged = 0;
    const auto eigenpairs = solve_raw_hermitian_smallest_eigenpairs(
        builder,
        num_eigs,
        tolerance,
        max_iter,
        true,
        num_converged
    );

    SlepcEigenvectorResult result;
    result.max_residual = 0.0;
    result.num_converged = num_converged;
    result.eigenvalues.reserve(eigenpairs.size());
    result.eigenvectors.reserve(eigenpairs.size());
    for (const auto& pair : eigenpairs) {
        result.eigenvalues.push_back(pair.eigenvalue);
        result.eigenvectors.push_back(pair.eigenvector);
        result.max_residual = std::max(result.max_residual, pair.residual);
    }
    return result;
}
