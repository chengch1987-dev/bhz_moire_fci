#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"
#include "SparseDiagonalization.hpp"
#include "SparseEigenMatrix.hpp"
#include "SparseMatrixBuilder.hpp"

#include <cassert>
#include <cmath>
#include <complex>
#include <string>
#include <vector>

namespace {

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

void assert_close(double lhs, double rhs, double tol = 1e-8) {
    assert(std::abs(lhs - rhs) < tol);
}

void test_sparse_conversion() {
    SparseMatrixBuilder builder(2, 2);
    builder.add(0, 0, {1.0, 0.0});
    builder.add(0, 1, {0.0, 2.0});
    builder.add(1, 0, {0.0, -2.0});
    builder.finalize();

    const auto dense = builder.to_dense_row_major();
    const Eigen::MatrixXcd sparse_dense = Eigen::MatrixXcd(to_eigen_sparse(builder));
    assert(std::abs(dense[0] - sparse_dense(0, 0)) < 1e-12);
    assert(std::abs(dense[1] - sparse_dense(0, 1)) < 1e-12);
    assert(std::abs(dense[2] - sparse_dense(1, 0)) < 1e-12);
}

void test_diagonal_sparse() {
    SparseMatrixBuilder builder(5, 5);
    builder.add(0, 0, {3.0, 0.0});
    builder.add(1, 1, {-2.0, 0.0});
    builder.add(2, 2, {1.0, 0.0});
    builder.add(3, 3, {-1.0, 0.0});
    builder.add(4, 4, {5.0, 0.0});
    builder.finalize();

    const auto result = diagonalize_sparse_hermitian_lowest(builder, 2, 4, 1000, 1e-10);
    assert(result.eigenvalues.size() == 2);
    assert_close(result.eigenvalues[0], -2.0);
    assert_close(result.eigenvalues[1], -1.0);
}

void test_two_by_two_complex() {
    SparseMatrixBuilder builder(2, 2);
    builder.add(0, 0, {1.0, 0.0});
    builder.add(0, 1, {0.0, 1.0});
    builder.add(1, 0, {0.0, -1.0});
    builder.add(1, 1, {1.0, 0.0});
    builder.finalize();

    const auto result = diagonalize_sparse_hermitian_lowest(builder, 2, 2, 1000, 1e-10);
    assert(result.eigenvalues.size() == 2);
    assert_close(result.eigenvalues[0], 0.0);
    assert_close(result.eigenvalues[1], 2.0);
}

void test_artificial_dense_comparison() {
    const FullBasis basis(4, 1, 2);
    const MomentumSector sector(basis, 3, 0);
    const std::vector<OneBodyTerm> one_body = {
        {0, 0, {1.0, 0.0}},
        {1, 1, {-0.5, 0.0}},
    };
    const std::vector<TwoBodyTerm> two_body = {
        {1, 2, 3, 0, {0.25, -0.5}},
        {0, 3, 2, 1, {0.25, 0.5}},
    };
    const SectorHamiltonianBuilder builder(sector, 4);
    const auto matrix = builder.build_sparse(one_body, two_body);
    const auto dense = diagonalize_dense_hermitian(matrix);
    const auto sparse = diagonalize_sparse_hermitian_lowest(matrix, 2, 3, 1000, 1e-10);
    for (size_t i = 0; i < sparse.eigenvalues.size(); ++i) {
        assert_close(sparse.eigenvalues[i], dense.eigenvalues[i], 1e-8);
    }
}

void test_imported_qwz_3x4_dense_comparison() {
    const int N1 = 3;
    const int N2 = 4;
    const int Ne = 4;
    const int Norb = N1 * N2;
    const std::string prefix = repo_path("data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4");
    const auto terms = HamiltonianTermInput::read(prefix + "_one_body.csv", prefix + "_two_body.csv", Norb);
    const FullBasis basis(N1, N2, Ne);

    for (const auto sector_pair : {std::pair<int, int>{1, 2}, std::pair<int, int>{0, 2}}) {
        const MomentumSector sector(basis, sector_pair.first, sector_pair.second);
        const SectorHamiltonianBuilder builder(sector, Norb);
        const auto matrix = builder.build_sparse(terms.one_body_terms, terms.two_body_terms);
        const auto dense = diagonalize_dense_hermitian(matrix, 3);
        const auto sparse = diagonalize_sparse_hermitian_lowest(matrix, 3, 10, 2000, 1e-10);
        for (size_t i = 0; i < sparse.eigenvalues.size(); ++i) {
            assert_close(sparse.eigenvalues[i], dense.eigenvalues[i], 1e-8);
        }
    }
}

}  // namespace

int main() {
    test_sparse_conversion();
    test_diagonal_sparse();
    test_two_by_two_complex();
    test_artificial_dense_comparison();
    test_imported_qwz_3x4_dense_comparison();
    return 0;
}
