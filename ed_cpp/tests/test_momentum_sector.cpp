#include "Basis.hpp"
#include "MomentumSector.hpp"
#include "Orbital.hpp"

#include <cassert>
#include <cstdint>

namespace {

std::pair<int, int> state_momentum(uint64_t state, int N1, int N2) {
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

}  // namespace

int main() {
    const int N1 = 3;
    const int N2 = 4;
    const int Ne = 4;
    const FullBasis basis(N1, N2, Ne);

    size_t sector_size_sum = 0;
    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const MomentumSector sector(basis, K1, K2);
            sector_size_sum += sector.size();

            for (const auto state : sector.states()) {
                const auto [state_K1, state_K2] = state_momentum(state, N1, N2);
                assert(state_K1 == K1);
                assert(state_K2 == K2);

                const int idx = sector.index_of(state);
                assert(idx >= 0);
                assert(static_cast<size_t>(idx) < sector.size());
                assert(sector.states()[static_cast<size_t>(idx)] == state);
            }

            const int other_K1 = (K1 + 1) % N1;
            const MomentumSector other_sector(basis, other_K1, K2);
            if (!other_sector.states().empty()) {
                assert(sector.index_of(other_sector.states().front()) == -1);
            }
        }
    }

    assert(sector_size_sum == basis.size());

    return 0;
}
