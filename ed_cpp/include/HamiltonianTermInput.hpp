#pragma once

#include "HamiltonianTerms.hpp"

#include <string>
#include <vector>

struct HamiltonianTermInput {
    std::vector<OneBodyTerm> one_body_terms;
    std::vector<TwoBodyTerm> two_body_terms;

    static std::vector<OneBodyTerm> read_one_body_csv(const std::string& path, int Norb);

    static std::vector<TwoBodyTerm> read_two_body_csv(const std::string& path, int Norb);

    static HamiltonianTermInput read(
        const std::string& one_body_path,
        const std::string& two_body_path,
        int Norb
    );
};
