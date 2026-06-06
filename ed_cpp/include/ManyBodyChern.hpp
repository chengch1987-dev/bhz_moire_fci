#pragma once

#include "Basis.hpp"
#include "MomentumSector.hpp"

#include <complex>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct LinkValue {
    double abs_det;
    double arg_det;
    std::complex<double> unit_det;
};

struct PlaquetteValue {
    double berry_phase;
};

using ComplexVector = std::vector<std::complex<double>>;
using ManifoldVectors = std::vector<ComplexVector>;

std::unordered_map<uint64_t, size_t> build_full_basis_index(const FullBasis& basis);

ComplexVector embed_sector_vector(
    const MomentumSector& sector,
    const ComplexVector& sector_vector,
    size_t full_dim,
    const std::unordered_map<uint64_t, size_t>& full_index
);

double vector_norm(const ComplexVector& vector);

LinkValue determinant_link(const ManifoldVectors& left, const ManifoldVectors& right);

double plaquette_phase(const LinkValue& U1, const LinkValue& U2_at_e1, const LinkValue& U1_at_e2, const LinkValue& U2);

double sum_chern_from_plaquettes(const std::vector<PlaquetteValue>& plaquettes);
