#pragma once

#include "HamiltonianTerms.hpp"
#include "SparseMatrixBuilder.hpp"
#include "SpinfulMomentumSector.hpp"

#include <complex>
#include <string>
#include <vector>

struct InterspinDensityTransferTerm {
    int up_create;
    int up_annihilate;
    int down_create;
    int down_annihilate;
    std::complex<double> amplitude;
};

// The projected QWZ two-body CSV stores density-transfer rows generated from
// k_up=d, k_down=c, q with a=d+q and b=c-q:
//   amp * d_a^dag d_b^dag d_c d_d.
// For opposite spins this maps to the distinguishable-sector monomial
//   amp * d_a,up^dag d_d,up d_b,down^dag d_c,down.
// The CSV amplitudes keep the exporter's density-transfer normalization,
// including its factor of 1/2; no same-spin exchange antisymmetrization is
// added here.
std::vector<InterspinDensityTransferTerm> interspin_density_terms_from_projected_density_csv(
    const std::vector<TwoBodyTerm>& density_transfer_terms
);

// Builds the Hermitian opposite-spin density-transfer operator from the same
// CSV convention by adding each mapped term and its interspin adjoint, then
// combining duplicates. This is the path to use for current QWZ real-data
// structure checks because the existing CSV is Hermitian in the same-spin
// normal-order convention, not directly in the opposite-spin reverse mapping.
std::vector<InterspinDensityTransferTerm> hermitian_interspin_density_terms_from_projected_density_csv(
    const std::vector<TwoBodyTerm>& density_transfer_terms,
    double drop_tolerance = 1e-14
);

std::vector<InterspinDensityTransferTerm> hermitian_interspin_density_terms(
    const std::vector<InterspinDensityTransferTerm>& raw_terms,
    double drop_tolerance = 1e-14
);

std::vector<InterspinDensityTransferTerm> read_interspin_density_transfer_csv(
    const std::string& path,
    int Norb
);

class SpinfulInterspinHamiltonian {
public:
    SpinfulInterspinHamiltonian(const SpinfulMomentumSector& sector, int Norb);

    SparseMatrixBuilder build_sparse(
        const std::vector<InterspinDensityTransferTerm>& terms,
        std::complex<double> prefactor = {1.0, 0.0},
        double drop_tolerance = 1e-14
    ) const;

private:
    const SpinfulMomentumSector& sector_;
    int Norb_;

    void validate_orbital(int orbital) const;
    void validate_terms(const std::vector<InterspinDensityTransferTerm>& terms) const;
};
