#pragma once

#include "Basis.hpp"
#include "DensityOperatorInput.hpp"
#include "MomentumSector.hpp"

#include <complex>
#include <vector>

struct StructureFactorPoint {
    int q1;
    int q2;
    double Sq;
};

std::vector<StructureFactorPoint> compute_projected_structure_factor(
    const FullBasis& basis,
    const std::vector<MomentumSector>& sectors,
    int source_K1,
    int source_K2,
    const std::vector<std::complex<double>>& psi,
    const DensityOperatorInput& density_ops
);
