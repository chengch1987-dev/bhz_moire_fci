#include "OperatorApply.hpp"

#include "FermionOps.hpp"

#include <stdexcept>

std::vector<std::complex<double>> apply_one_body_operator(
    const MomentumSector& source_sector,
    const MomentumSector& target_sector,
    const std::vector<OneBodyTerm>& terms,
    const std::vector<std::complex<double>>& source_vector
) {
    if (source_vector.size() != source_sector.size()) {
        throw std::invalid_argument("source vector length does not match source sector size");
    }

    std::vector<std::complex<double>> output(target_sector.size(), {0.0, 0.0});
    for (size_t col = 0; col < source_sector.states().size(); ++col) {
        const uint64_t state = source_sector.states()[col];
        const std::complex<double> coeff = source_vector[col];
        if (coeff == std::complex<double>{0.0, 0.0}) {
            continue;
        }
        for (const auto& term : terms) {
            const OpResult annihilated = annihilate(state, term.b);
            if (!annihilated.valid) {
                continue;
            }
            const OpResult created = create(annihilated.state, term.a);
            if (!created.valid) {
                continue;
            }
            const int row = target_sector.index_of(created.state);
            if (row < 0) {
                continue;
            }
            output[static_cast<size_t>(row)] +=
                term.amplitude * static_cast<double>(annihilated.sign * created.sign) * coeff;
        }
    }
    return output;
}
