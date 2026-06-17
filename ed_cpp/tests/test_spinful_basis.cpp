#include "Combinatorics.hpp"
#include "SpinfulBasis.hpp"

#include <cassert>
#include <cstdint>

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
    {
        const SpinfulBasis basis(2, 2, 1, 1);
        assert(basis.N1() == 2);
        assert(basis.N2() == 2);
        assert(basis.Norb() == 4);
        assert(basis.Nup() == 1);
        assert(basis.Ndown() == 1);
        assert(basis.size() == 16);
        assert(basis.size() == binomial(4, 1) * binomial(4, 1));
        assert(basis.states().front().state.up == uint64_t{1});
        assert(basis.states().front().state.down == uint64_t{1});
        assert(basis.states().back().state.up == (uint64_t{1} << 3));
        assert(basis.states().back().state.down == (uint64_t{1} << 3));

        for (const auto& info : basis.states()) {
            assert(popcount_u64(info.state.up) == 1);
            assert(popcount_u64(info.state.down) == 1);
            assert(info.K1 >= 0 && info.K1 < basis.N1());
            assert(info.K2 >= 0 && info.K2 < basis.N2());
        }
    }

    {
        const SpinfulBasis basis(3, 4, 4, 4);
        assert(basis.Norb() == 12);
        assert(basis.size() == 245025);
        assert(basis.size() == binomial(12, 4) * binomial(12, 4));
        assert(popcount_u64(basis.states().front().state.up) == 4);
        assert(popcount_u64(basis.states().front().state.down) == 4);
        assert(popcount_u64(basis.states().back().state.up) == 4);
        assert(popcount_u64(basis.states().back().state.down) == 4);

        for (const auto& info : basis.states()) {
            assert(popcount_u64(info.state.up) == 4);
            assert(popcount_u64(info.state.down) == 4);
        }
    }

    return 0;
}
