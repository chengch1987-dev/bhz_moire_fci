#include "StructureFactor.hpp"

#include "OperatorApply.hpp"
#include "Orbital.hpp"

#include <cmath>
#include <stdexcept>

namespace {

const MomentumSector* find_sector(const std::vector<MomentumSector>& sectors, int K1, int K2) {
    for (const auto& sector : sectors) {
        if (sector.K1() == K1 && sector.K2() == K2) {
            return &sector;
        }
    }
    return nullptr;
}

double norm_squared(const std::vector<std::complex<double>>& vector) {
    double result = 0.0;
    for (const auto& value : vector) {
        result += std::norm(value);
    }
    return result;
}

}  // namespace

std::vector<StructureFactorPoint> compute_projected_structure_factor(
    const FullBasis& basis,
    const std::vector<MomentumSector>& sectors,
    int source_K1,
    int source_K2,
    const std::vector<std::complex<double>>& psi,
    const DensityOperatorInput& density_ops
) {
    const MomentumSector* source_sector = find_sector(sectors, mod_int(source_K1, basis.N1()), mod_int(source_K2, basis.N2()));
    if (source_sector == nullptr) {
        throw std::invalid_argument("source momentum sector was not supplied");
    }
    if (psi.size() != source_sector->size()) {
        throw std::invalid_argument("psi length does not match source sector size");
    }

    std::vector<StructureFactorPoint> result;
    for (const auto& q : density_ops.q_vectors()) {
        const int q1 = q.first;
        const int q2 = q.second;
        const int target_K1 = mod_int(source_sector->K1() + q1, basis.N1());
        const int target_K2 = mod_int(source_sector->K2() + q2, basis.N2());
        const MomentumSector* target_sector = find_sector(sectors, target_K1, target_K2);
        if (target_sector == nullptr) {
            throw std::invalid_argument("target momentum sector was not supplied");
        }

        const auto phi = apply_one_body_operator(*source_sector, *target_sector, density_ops.terms_for_q(q1, q2), psi);
        result.push_back({q1, q2, norm_squared(phi) / static_cast<double>(basis.Norb())});
    }
    return result;
}
