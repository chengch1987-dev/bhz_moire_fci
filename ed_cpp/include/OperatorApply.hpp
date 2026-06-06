#pragma once

#include "HamiltonianTerms.hpp"
#include "MomentumSector.hpp"

#include <complex>
#include <vector>

std::vector<std::complex<double>> apply_one_body_operator(
    const MomentumSector& source_sector,
    const MomentumSector& target_sector,
    const std::vector<OneBodyTerm>& terms,
    const std::vector<std::complex<double>>& source_vector
);
