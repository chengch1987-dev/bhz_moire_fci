#include "Basis.hpp"
#include "Combinatorics.hpp"

#include <cassert>
#include <cstdint>
#include <vector>

namespace {

int popcount_u64(uint64_t state) {
    int count = 0;
    while (state != 0) {
        state &= state - 1;
        ++count;
    }
    return count;
}

}  // namespace

int main() {
    struct Case {
        int N1;
        int N2;
        int Ne;
        uint64_t expected;
    };

    const std::vector<Case> cases = {
        {3, 4, 4, 495},
        {3, 5, 5, 3003},
        {3, 6, 6, 18564},
        {2, 2, 0, 1},
        {2, 2, 4, 1},
    };

    for (const auto& c : cases) {
        const FullBasis basis(c.N1, c.N2, c.Ne);
        assert(basis.size() == c.expected);
        assert(basis.size() == binomial(c.N1 * c.N2, c.Ne));

        for (const auto& info : basis.states()) {
            assert(popcount_u64(info.state) == c.Ne);
            assert(info.K1 >= 0 && info.K1 < c.N1);
            assert(info.K2 >= 0 && info.K2 < c.N2);
        }
    }

    return 0;
}
