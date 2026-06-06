#pragma once

#include "HamiltonianTerms.hpp"

#include <complex>
#include <string>
#include <utility>
#include <vector>

struct DensityOperatorTerm {
    int q1;
    int q2;
    int a;
    int b;
    std::complex<double> amplitude;
};

class DensityOperatorInput {
public:
    static DensityOperatorInput read_csv(const std::string& path, int Norb);

    std::vector<std::pair<int, int>> q_vectors() const;
    std::vector<OneBodyTerm> terms_for_q(int q1, int q2) const;

private:
    std::vector<DensityOperatorTerm> terms_;
};
