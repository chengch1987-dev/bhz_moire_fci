#pragma once

#include "HamiltonianTerms.hpp"
#include "SparseMatrixBuilder.hpp"
#include "SpinfulMomentumSector.hpp"

#include <vector>

class SpinfulDecoupledHamiltonian {
public:
    SpinfulDecoupledHamiltonian(const SpinfulMomentumSector& sector, int Norb);

    SparseMatrixBuilder build_sparse(
        const std::vector<OneBodyTerm>& one_body_terms,
        const std::vector<TwoBodyTerm>& two_body_terms,
        double drop_tolerance = 1e-14
    ) const;

private:
    const SpinfulMomentumSector& sector_;
    int Norb_;

    void validate_orbital(int orbital) const;
    void validate_terms(
        const std::vector<OneBodyTerm>& one_body_terms,
        const std::vector<TwoBodyTerm>& two_body_terms
    ) const;
};
