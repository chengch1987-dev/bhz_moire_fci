#pragma once

#include "SpinfulBasis.hpp"

#include <cstddef>
#include <unordered_map>
#include <vector>

class SpinfulMomentumSector {
public:
    SpinfulMomentumSector(const SpinfulBasis& basis, int K1, int K2);

    int K1() const;
    int K2() const;
    size_t size() const;
    const std::vector<SpinfulState>& states() const;

    int index_of(const SpinfulState& state) const;

private:
    int K1_;
    int K2_;
    std::vector<SpinfulState> states_;
    std::unordered_map<SpinfulState, int, SpinfulStateHash> index_of_;
};
