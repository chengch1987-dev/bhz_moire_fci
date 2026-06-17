#include "SpinfulInterspinHamiltonian.hpp"

#include "SpinfulFermionOps.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>

namespace {

using TermKey = std::array<int, 4>;

TermKey key_for(const InterspinDensityTransferTerm& term) {
    return {term.up_create, term.up_annihilate, term.down_create, term.down_annihilate};
}

TermKey adjoint_key_for(const InterspinDensityTransferTerm& term) {
    return {term.up_annihilate, term.up_create, term.down_annihilate, term.down_create};
}

}  // namespace

std::vector<InterspinDensityTransferTerm> interspin_density_terms_from_projected_density_csv(
    const std::vector<TwoBodyTerm>& density_transfer_terms
) {
    std::vector<InterspinDensityTransferTerm> terms;
    terms.reserve(density_transfer_terms.size());
    for (const auto& term : density_transfer_terms) {
        terms.push_back({
            term.a,
            term.d,
            term.b,
            term.c,
            term.amplitude,
        });
    }
    return terms;
}

std::vector<InterspinDensityTransferTerm> hermitian_interspin_density_terms_from_projected_density_csv(
    const std::vector<TwoBodyTerm>& density_transfer_terms,
    double drop_tolerance
) {
    if (drop_tolerance < 0.0) {
        throw std::invalid_argument("drop_tolerance must be nonnegative");
    }

    std::map<TermKey, std::complex<double>> values;
    for (const auto& term : interspin_density_terms_from_projected_density_csv(density_transfer_terms)) {
        values[key_for(term)] += 0.5 * term.amplitude;
        values[adjoint_key_for(term)] += 0.5 * std::conj(term.amplitude);
    }

    std::vector<InterspinDensityTransferTerm> terms;
    terms.reserve(values.size());
    for (const auto& item : values) {
        if (std::abs(item.second) <= drop_tolerance) {
            continue;
        }
        terms.push_back({
            item.first[0],
            item.first[1],
            item.first[2],
            item.first[3],
            item.second,
        });
    }
    return terms;
}

SpinfulInterspinHamiltonian::SpinfulInterspinHamiltonian(
    const SpinfulMomentumSector& sector,
    int Norb
) : sector_(sector), Norb_(Norb) {
    if (Norb_ < 1 || Norb_ > 64) {
        throw std::invalid_argument("SpinfulInterspinHamiltonian requires 1 <= Norb <= 64");
    }
}

SparseMatrixBuilder SpinfulInterspinHamiltonian::build_sparse(
    const std::vector<InterspinDensityTransferTerm>& terms,
    std::complex<double> prefactor,
    double drop_tolerance
) const {
    validate_terms(terms);

    SparseMatrixBuilder matrix(static_cast<int>(sector_.size()), static_cast<int>(sector_.size()));
    for (size_t col = 0; col < sector_.states().size(); ++col) {
        const SpinfulState state = sector_.states()[col];
        for (const auto& term : terms) {
            const SpinfulOpResult result = apply_interspin_density_transfer(
                state,
                term.up_create,
                term.up_annihilate,
                term.down_create,
                term.down_annihilate
            );
            if (!result.valid) {
                continue;
            }
            const int row = sector_.index_of(result.state);
            if (row >= 0) {
                matrix.add(
                    row,
                    static_cast<int>(col),
                    prefactor * term.amplitude * static_cast<double>(result.sign)
                );
            }
        }
    }

    matrix.finalize(drop_tolerance);
    return matrix;
}

void SpinfulInterspinHamiltonian::validate_orbital(int orbital) const {
    if (orbital < 0 || orbital >= Norb_) {
        throw std::invalid_argument("interspin density-transfer orbital index is out of range");
    }
}

void SpinfulInterspinHamiltonian::validate_terms(
    const std::vector<InterspinDensityTransferTerm>& terms
) const {
    for (const auto& term : terms) {
        validate_orbital(term.up_create);
        validate_orbital(term.up_annihilate);
        validate_orbital(term.down_create);
        validate_orbital(term.down_annihilate);
    }
}
