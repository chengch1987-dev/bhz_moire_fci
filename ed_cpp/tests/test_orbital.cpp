#include "Orbital.hpp"

#include <cassert>
#include <vector>

int main() {
    const std::vector<std::pair<int, int>> sizes = {
        {1, 1},
        {2, 3},
        {3, 4},
        {5, 2},
        {4, 6},
    };

    for (const auto& [N1, N2] : sizes) {
        for (int k2 = 0; k2 < N2; ++k2) {
            for (int k1 = 0; k1 < N1; ++k1) {
                const int idx = index(k1, k2, N1, N2);
                const auto [kk1, kk2] = momentum(idx, N1, N2);
                assert(kk1 == k1);
                assert(kk2 == k2);
            }
        }
    }

    assert(mod_int(-1, 5) == 4);
    assert(mod_int(6, 5) == 1);
    assert(index(-1, -1, 3, 4) == index(2, 3, 3, 4));

    return 0;
}
