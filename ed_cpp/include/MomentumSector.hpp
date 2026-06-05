#pragma once

#include "Basis.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

class MomentumSector {
public:
    MomentumSector(const FullBasis& basis, int K1, int K2);

    int K1() const;
    int K2() const;
    size_t size() const;
    const std::vector<uint64_t>& states() const;

    int index_of(uint64_t state) const;

private:
    int K1_;
    int K2_;
    std::vector<uint64_t> states_;
    std::unordered_map<uint64_t, int> index_of_;
};
