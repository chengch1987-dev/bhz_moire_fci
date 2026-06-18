#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTerms.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"
#include "SlepcSolver.hpp"
#include "SparseDiagonalization.hpp"
#include "SparseMatrixBuilder.hpp"

#include <slepceps.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>
#include <vector>

namespace {

void assert_close(double lhs, double rhs, double tol) {
    assert(std::abs(lhs - rhs) <= tol);
}

void test_known_complex_hermitian_matrix() {
    SparseMatrixBuilder matrix(2, 2);
    matrix.add(0, 0, {1.0, 0.0});
    matrix.add(0, 1, {0.0, 1.0});
    matrix.add(1, 0, {0.0, -1.0});
    matrix.add(1, 1, {2.0, 0.0});
    matrix.finalize();

    const auto result = solve_hermitian_smallest_eigenvalues_with_slepc(matrix, 2);
    const std::vector<double> expected = {
        (3.0 - std::sqrt(5.0)) / 2.0,
        (3.0 + std::sqrt(5.0)) / 2.0,
    };

    double max_error = 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
        max_error = std::max(max_error, std::abs(result.eigenvalues[i] - expected[i]));
    }

    std::cout << "known_matrix_nev=2\n";
    std::cout << "known_matrix_max_eigenvalue_error=" << max_error << "\n";
    std::cout << "known_matrix_max_residual=" << result.max_residual << "\n";

    assert(result.eigenvalues.size() == 2);
    assert(max_error < 1e-10);
    assert(result.max_residual < 1e-10);
}

std::vector<std::complex<double>> apply_sparse(
    const SparseMatrixBuilder& matrix,
    const std::vector<std::complex<double>>& vector
) {
    std::vector<std::complex<double>> result(vector.size(), {0.0, 0.0});
    for (const auto& entry : matrix.entries()) {
        result[static_cast<size_t>(entry.row)] += entry.value * vector[static_cast<size_t>(entry.col)];
    }
    return result;
}

double vector_norm(const std::vector<std::complex<double>>& vector) {
    double norm2 = 0.0;
    for (const auto& value : vector) {
        norm2 += std::norm(value);
    }
    return std::sqrt(norm2);
}

void test_known_complex_hermitian_eigenvectors() {
    SparseMatrixBuilder matrix(2, 2);
    matrix.add(0, 0, {1.0, 0.0});
    matrix.add(0, 1, {0.0, 1.0});
    matrix.add(1, 0, {0.0, -1.0});
    matrix.add(1, 1, {2.0, 0.0});
    matrix.finalize();

    const auto result = solve_hermitian_smallest_eigenpairs_with_slepc(matrix, 2);
    assert(result.eigenvalues.size() == 2);
    assert(result.eigenvectors.size() == 2);

    double max_norm_error = 0.0;
    double max_equation_error = 0.0;
    for (size_t eig = 0; eig < result.eigenvectors.size(); ++eig) {
        const auto& vector = result.eigenvectors[eig];
        assert(vector.size() == 2);
        max_norm_error = std::max(max_norm_error, std::abs(vector_norm(vector) - 1.0));

        const auto applied = apply_sparse(matrix, vector);
        std::vector<std::complex<double>> residual(vector.size(), {0.0, 0.0});
        for (size_t i = 0; i < vector.size(); ++i) {
            residual[i] = applied[i] - result.eigenvalues[eig] * vector[i];
        }
        max_equation_error = std::max(max_equation_error, vector_norm(residual));
    }

    std::cout << "known_matrix_eigenvectors_max_norm_error=" << max_norm_error << "\n";
    std::cout << "known_matrix_eigenvectors_max_equation_error=" << max_equation_error << "\n";
    assert(max_norm_error < 1e-10);
    assert(max_equation_error < 1e-10);
}

void test_small_ed_sector_against_dense_solver() {
    const int N1 = 2;
    const int N2 = 3;
    const int Ne = 2;
    const int Norb = N1 * N2;
    const FullBasis basis(N1, N2, Ne);
    const MomentumSector sector(basis, 1, 2);

    const std::vector<OneBodyTerm> one_body = {
        {0, 0, {-0.30, 0.0}},
        {1, 1, {0.15, 0.0}},
        {2, 2, {0.25, 0.0}},
        {3, 3, {-0.10, 0.0}},
        {4, 4, {0.35, 0.0}},
        {5, 5, {-0.20, 0.0}},
    };
    const std::vector<TwoBodyTerm> two_body = {
        {1, 4, 5, 0, {0.18, -0.07}},
        {0, 5, 4, 1, {0.18, 0.07}},
    };

    const SectorHamiltonianBuilder builder(sector, Norb);
    const auto matrix = builder.build_sparse(one_body, two_body);
    const double hermiticity_error = max_sparse_hermiticity_error(matrix);
    assert(hermiticity_error < 1e-12);

    const int nev = std::min<int>(4, static_cast<int>(sector.size()));
    const auto dense = diagonalize_dense_hermitian(matrix, nev, 1e-12);
    const auto slepc = solve_hermitian_smallest_eigenvalues_with_slepc(matrix, nev);

    double max_error = 0.0;
    for (int i = 0; i < nev; ++i) {
        max_error = std::max(max_error, std::abs(slepc.eigenvalues[static_cast<size_t>(i)] - dense.eigenvalues[static_cast<size_t>(i)]));
    }

    std::cout << "ed_sector_N1=2\n";
    std::cout << "ed_sector_N2=3\n";
    std::cout << "ed_sector_Ne=2\n";
    std::cout << "ed_sector_K1=1\n";
    std::cout << "ed_sector_K2=2\n";
    std::cout << "ed_sector_dimension=" << sector.size() << "\n";
    std::cout << "ed_sector_nev=" << nev << "\n";
    std::cout << "ed_sector_hermiticity_error=" << hermiticity_error << "\n";
    std::cout << "ed_sector_max_eigenvalue_error=" << max_error << "\n";
    std::cout << "ed_sector_max_residual=" << slepc.max_residual << "\n";

    assert(slepc.eigenvalues.size() == static_cast<size_t>(nev));
    assert(max_error < 1e-10);
    assert(slepc.max_residual < 1e-10);
}

}  // namespace

int main(int argc, char** argv) {
    SlepcInitialize(&argc, &argv, nullptr, nullptr);

#if !defined(PETSC_USE_COMPLEX)
    PetscPrintf(PETSC_COMM_WORLD, "SLEPc ED adapter test requires a complex PETSc/SLEPc build\n");
    SlepcFinalize();
    return 1;
#else
    test_known_complex_hermitian_matrix();
    test_known_complex_hermitian_eigenvectors();
    test_small_ed_sector_against_dense_solver();

    SlepcFinalize();
    return 0;
#endif
}
