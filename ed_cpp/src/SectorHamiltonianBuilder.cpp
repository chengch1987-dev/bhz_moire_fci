#include "SectorHamiltonianBuilder.hpp"

#include "FermionOps.hpp"

#include <stdexcept>

SectorHamiltonianBuilder::SectorHamiltonianBuilder(const MomentumSector& sector, int Norb)
    : sector_(sector), Norb_(Norb) {
    if (Norb_ < 1 || Norb_ > 64) {
        throw std::invalid_argument("SectorHamiltonianBuilder requires 1 <= Norb <= 64");
    }
}

SparseMatrixBuilder SectorHamiltonianBuilder::build_sparse(
    const std::vector<OneBodyTerm>& one_body_terms,
    const std::vector<TwoBodyTerm>& two_body_terms,
    double drop_tolerance
) const {
    validate_terms(one_body_terms, two_body_terms);

    SparseMatrixBuilder matrix(static_cast<int>(sector_.size()), static_cast<int>(sector_.size()));

    for (size_t col = 0; col < sector_.states().size(); ++col) {
        const uint64_t state = sector_.states()[col];

        for (const auto& term : one_body_terms) {
            const OpResult annihilated = annihilate(state, term.b);
            if (!annihilated.valid) {
                continue;
            }
            const OpResult created = create(annihilated.state, term.a);
            if (!created.valid) {
                continue;
            }

            const int row = sector_.index_of(created.state);
            if (row < 0) {
                continue;
            }
            matrix.add(row, static_cast<int>(col), term.amplitude * static_cast<double>(annihilated.sign * created.sign));
        }

        for (const auto& term : two_body_terms) {
            const OpResult result = apply_two_body(state, term.a, term.b, term.c, term.d);
            if (!result.valid) {
                continue;
            }

            const int row = sector_.index_of(result.state);
            if (row < 0) {
                continue;
            }
            matrix.add(row, static_cast<int>(col), term.amplitude * static_cast<double>(result.sign));
        }
    }

    matrix.finalize(drop_tolerance);
    return matrix;
}

void SectorHamiltonianBuilder::validate_orbital(int orbital) const {
    if (orbital < 0 || orbital >= Norb_) {
        throw std::invalid_argument("Hamiltonian term orbital index is out of range");
    }
}

void SectorHamiltonianBuilder::validate_terms(
    const std::vector<OneBodyTerm>& one_body_terms,
    const std::vector<TwoBodyTerm>& two_body_terms
) const {
    for (const auto& term : one_body_terms) {
        validate_orbital(term.a);
        validate_orbital(term.b);
    }
    for (const auto& term : two_body_terms) {
        validate_orbital(term.a);
        validate_orbital(term.b);
        validate_orbital(term.c);
        validate_orbital(term.d);
    }
}
