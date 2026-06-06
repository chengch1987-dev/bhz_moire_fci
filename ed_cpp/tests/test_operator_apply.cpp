#include "Basis.hpp"
#include "HamiltonianTerms.hpp"
#include "MomentumSector.hpp"
#include "OperatorApply.hpp"
#include "SparseMatrixBuilder.hpp"

#include <cassert>
#include <complex>
#include <stdexcept>
#include <vector>

namespace {

void test_apply_between_one_particle_sectors() {
    const FullBasis basis(3, 1, 1);
    const MomentumSector source(basis, 0, 0);
    const MomentumSector target(basis, 1, 0);
    assert(source.size() == 1);
    assert(target.size() == 1);

    const std::vector<OneBodyTerm> terms{{1, 0, {2.0, 0.5}}};
    const std::vector<std::complex<double>> source_vector{{1.0, -1.0}};
    const auto output = apply_one_body_operator(source, target, terms, source_vector);
    assert(output.size() == 1);
    assert(std::abs(output[0] - terms[0].amplitude * source_vector[0]) < 1e-14);
}

void test_apply_agrees_with_manual_rectangular_matrix() {
    const FullBasis basis(3, 1, 1);
    const MomentumSector source(basis, 0, 0);
    const MomentumSector target(basis, 1, 0);
    const std::vector<OneBodyTerm> terms{
        {1, 0, {1.0, 2.0}},
        {2, 0, {10.0, 0.0}},
    };
    const std::vector<std::complex<double>> source_vector{{0.25, 0.5}};
    const auto output = apply_one_body_operator(source, target, terms, source_vector);

    SparseMatrixBuilder matrix(static_cast<int>(target.size()), static_cast<int>(source.size()));
    matrix.add(0, 0, {1.0, 2.0});
    matrix.finalize();
    const auto dense = matrix.to_dense_row_major();
    assert(std::abs(output[0] - dense[0] * source_vector[0]) < 1e-14);
}

void test_bad_vector_size_throws() {
    const FullBasis basis(3, 1, 1);
    const MomentumSector source(basis, 0, 0);
    const MomentumSector target(basis, 1, 0);
    bool threw = false;
    try {
        (void)apply_one_body_operator(source, target, {}, {});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    test_apply_between_one_particle_sectors();
    test_apply_agrees_with_manual_rectangular_matrix();
    test_bad_vector_size_throws();
    return 0;
}
