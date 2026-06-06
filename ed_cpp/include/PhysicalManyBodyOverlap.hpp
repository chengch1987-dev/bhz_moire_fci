#pragma once

#include "ManyBodyChern.hpp"
#include "TwistOrbitalOverlapInput.hpp"

#include <complex>
#include <cstdint>
#include <unordered_map>
#include <vector>

struct ManyBodyOrbitalLinkResult {
    uint64_t target_state;
    std::complex<double> determinant;
};

ManyBodyOrbitalLinkResult apply_orbital_link_to_state(
    uint64_t source_state,
    const std::vector<OrbitalLinkTerm>& link_terms
);

LinkValue physical_determinant_link(
    const ManifoldVectors& left,
    const ManifoldVectors& right,
    const std::vector<uint64_t>& full_basis_states,
    const std::unordered_map<uint64_t, size_t>& full_index,
    const std::vector<OrbitalLinkTerm>& link_terms
);
