#include "ManyBodyChern.hpp"

#include <cassert>
#include <cmath>
#include <complex>
#include <vector>

namespace {

void test_constant_subspace_chern_zero() {
    ManifoldVectors subspace = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
    };
    std::vector<PlaquetteValue> plaquettes;
    for (int n = 0; n < 9; ++n) {
        const auto U1 = determinant_link(subspace, subspace);
        const auto U2 = determinant_link(subspace, subspace);
        plaquettes.push_back({plaquette_phase(U1, U2, U1, U2)});
    }
    assert(std::abs(sum_chern_from_plaquettes(plaquettes)) < 1e-12);
}

void test_synthetic_plaquette_sum() {
    constexpr double pi = 3.141592653589793238462643383279502884;
    std::vector<PlaquetteValue> plaquettes = {{0.25 * pi}, {0.25 * pi}, {0.5 * pi}, {pi}};
    assert(std::abs(sum_chern_from_plaquettes(plaquettes) - 1.0) < 1e-12);
}

void test_embedding_preserves_norm() {
    const FullBasis basis(2, 2, 1);
    const MomentumSector sector(basis, 1, 0);
    assert(sector.size() == 1);
    const auto full_index = build_full_basis_index(basis);
    ComplexVector sector_vector = {std::complex<double>{0.6, 0.8}};
    const auto embedded = embed_sector_vector(sector, sector_vector, basis.size(), full_index);
    assert(std::abs(vector_norm(embedded) - 1.0) < 1e-12);
}

void test_link_same_unitary_rotation_invariance() {
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    ManifoldVectors left = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
    };
    ManifoldVectors right = {
        {0.8, 0.1, 0.0},
        {-0.1, 0.8, 0.0},
    };
    ManifoldVectors left_rot = {
        {inv_sqrt2, inv_sqrt2, 0.0},
        {-inv_sqrt2, inv_sqrt2, 0.0},
    };
    ManifoldVectors right_rot = {
        {inv_sqrt2 * (right[0][0] + right[1][0]), inv_sqrt2 * (right[0][1] + right[1][1]), 0.0},
        {inv_sqrt2 * (-right[0][0] + right[1][0]), inv_sqrt2 * (-right[0][1] + right[1][1]), 0.0},
    };
    const auto original = determinant_link(left, right);
    const auto rotated = determinant_link(left_rot, right_rot);
    assert(std::abs(original.abs_det - rotated.abs_det) < 1e-12);
    assert(std::abs(original.unit_det - rotated.unit_det) < 1e-12);
}

}  // namespace

int main() {
    test_constant_subspace_chern_zero();
    test_synthetic_plaquette_sum();
    test_embedding_preserves_norm();
    test_link_same_unitary_rotation_invariance();
    return 0;
}
