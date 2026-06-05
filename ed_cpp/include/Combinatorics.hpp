#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

inline uint64_t binomial(int n, int k) {
    if (n < 0 || k < 0 || k > n) {
        return 0;
    }
    if (k > n - k) {
        k = n - k;
    }

    uint64_t result = 1;
    for (int i = 1; i <= k; ++i) {
        const uint64_t numerator = static_cast<uint64_t>(n - k + i);
        if (result > std::numeric_limits<uint64_t>::max() / numerator) {
            throw std::overflow_error("binomial overflow");
        }
        result *= numerator;
        result /= static_cast<uint64_t>(i);
    }
    return result;
}
