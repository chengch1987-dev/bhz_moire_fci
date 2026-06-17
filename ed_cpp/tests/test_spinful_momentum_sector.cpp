#include "Orbital.hpp"
#include "SpinfulBasis.hpp"
#include "SpinfulMomentumSector.hpp"

#include <cassert>
#include <cstdint>
#include <utility>

namespace {

std::pair<int, int> bitstring_momentum(uint64_t state, int N1, int N2) {
    int K1 = 0;
    int K2 = 0;
    for (int idx = 0; idx < N1 * N2; ++idx) {
        if (((state >> idx) & uint64_t{1}) == 0) {
            continue;
        }
        const auto [k1, k2] = momentum(idx, N1, N2);
        K1 = mod_int(K1 + k1, N1);
        K2 = mod_int(K2 + k2, N2);
    }
    return {K1, K2};
}

std::pair<int, int> spinful_state_momentum(const SpinfulState& state, int N1, int N2) {
    const auto [up_K1, up_K2] = bitstring_momentum(state.up, N1, N2);
    const auto [down_K1, down_K2] = bitstring_momentum(state.down, N1, N2);
    return {mod_int(up_K1 + down_K1, N1), mod_int(up_K2 + down_K2, N2)};
}

}  // namespace

int main() {
    {
        const SpinfulBasis basis(2, 2, 1, 1);
        size_t sector_size_sum = 0;
        for (int K2 = 0; K2 < basis.N2(); ++K2) {
            for (int K1 = 0; K1 < basis.N1(); ++K1) {
                const SpinfulMomentumSector sector(basis, K1, K2);
                assert(sector.K1() == K1);
                assert(sector.K2() == K2);
                sector_size_sum += sector.size();

                for (const auto& state : sector.states()) {
                    const auto [state_K1, state_K2] =
                        spinful_state_momentum(state, basis.N1(), basis.N2());
                    assert(state_K1 == K1);
                    assert(state_K2 == K2);

                    const int idx = sector.index_of(state);
                    assert(idx >= 0);
                    assert(static_cast<size_t>(idx) < sector.size());
                    assert(sector.states()[static_cast<size_t>(idx)] == state);
                }
            }
        }
        assert(sector_size_sum == basis.size());
    }

    {
        const SpinfulBasis basis(3, 4, 4, 4);
        size_t sector_size_sum = 0;
        for (int K2 = 0; K2 < basis.N2(); ++K2) {
            for (int K1 = 0; K1 < basis.N1(); ++K1) {
                const SpinfulMomentumSector sector(basis, K1, K2);
                sector_size_sum += sector.size();

                for (const auto& state : sector.states()) {
                    const auto [state_K1, state_K2] =
                        spinful_state_momentum(state, basis.N1(), basis.N2());
                    assert(state_K1 == K1);
                    assert(state_K2 == K2);
                }
            }
        }
        assert(sector_size_sum == 245025);
        assert(sector_size_sum == basis.size());
    }

    return 0;
}
