#include "PhysicalManyBodyOverlap.hpp"

#include <cassert>
#include <cmath>

namespace {

std::vector<OrbitalLinkTerm> identity_link(int Norb, std::complex<double> phase = {1.0, 0.0}) {
    std::vector<OrbitalLinkTerm> terms;
    for (int orb = 0; orb < Norb; ++orb) {
        terms.push_back({0, 0, 1, orb, orb, phase, false});
    }
    return terms;
}

void test_identity_map() {
    const auto terms = identity_link(4);
    const auto result = apply_orbital_link_to_state(0b0101, terms);
    assert(result.target_state == 0b0101);
    assert(std::abs(result.determinant - std::complex<double>{1.0, 0.0}) < 1e-12);
}

void test_phase_only_map() {
    const std::complex<double> phase{0.0, 1.0};
    const auto terms = identity_link(4, phase);
    const auto result = apply_orbital_link_to_state(0b0101, terms);
    assert(result.target_state == 0b0101);
    assert(std::abs(result.determinant - phase * phase) < 1e-12);
}

void test_cyclic_boundary_sign() {
    std::vector<OrbitalLinkTerm> terms = {
        {0, 0, 1, 0, 1, {1.0, 0.0}, true},
        {0, 0, 1, 1, 2, {1.0, 0.0}, true},
        {0, 0, 1, 2, 0, {1.0, 0.0}, true},
    };
    const auto result = apply_orbital_link_to_state(0b101, terms);
    assert(result.target_state == 0b011);
    assert(std::abs(result.determinant + std::complex<double>{1.0, 0.0}) < 1e-12);
}

void test_physical_equals_coefficient_for_identity() {
    ManifoldVectors left = {{1.0, 0.0}, {0.0, 1.0}};
    ManifoldVectors right = {{1.0, 0.0}, {0.0, 1.0}};
    std::vector<uint64_t> states = {0b01, 0b10};
    std::unordered_map<uint64_t, size_t> index = {{0b01, 0}, {0b10, 1}};
    const auto coeff = determinant_link(left, right);
    const auto physical = physical_determinant_link(left, right, states, index, identity_link(2));
    assert(std::abs(coeff.abs_det - physical.abs_det) < 1e-12);
    assert(std::abs(coeff.unit_det - physical.unit_det) < 1e-12);
}

void test_unitary_rotation_invariance() {
    const double s = 1.0 / std::sqrt(2.0);
    ManifoldVectors left = {{1.0, 0.0}, {0.0, 1.0}};
    ManifoldVectors right = left;
    ManifoldVectors left_rot = {{s, s}, {-s, s}};
    ManifoldVectors right_rot = left_rot;
    std::vector<uint64_t> states = {0b01, 0b10};
    std::unordered_map<uint64_t, size_t> index = {{0b01, 0}, {0b10, 1}};
    const auto original = physical_determinant_link(left, right, states, index, identity_link(2));
    const auto rotated = physical_determinant_link(left_rot, right_rot, states, index, identity_link(2));
    assert(std::abs(original.abs_det - rotated.abs_det) < 1e-12);
    assert(std::abs(original.unit_det - rotated.unit_det) < 1e-12);
}

}  // namespace

int main() {
    test_identity_map();
    test_phase_only_map();
    test_cyclic_boundary_sign();
    test_physical_equals_coefficient_for_identity();
    test_unitary_rotation_invariance();
    return 0;
}
