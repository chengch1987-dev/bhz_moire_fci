#pragma once

#include <stdexcept>
#include <utility>

inline int mod_int(int a, int n) {
    if (n <= 0) {
        throw std::invalid_argument("mod_int requires n > 0");
    }
    const int r = a % n;
    return r < 0 ? r + n : r;
}

inline int index(int k1, int k2, int N1, int N2) {
    if (N1 <= 0 || N2 <= 0) {
        throw std::invalid_argument("index requires positive torus dimensions");
    }
    const int kk1 = mod_int(k1, N1);
    const int kk2 = mod_int(k2, N2);
    return kk1 + N1 * kk2;
}

inline std::pair<int, int> momentum(int idx, int N1, int N2) {
    if (N1 <= 0 || N2 <= 0) {
        throw std::invalid_argument("momentum requires positive torus dimensions");
    }
    const int Norb = N1 * N2;
    if (idx < 0 || idx >= Norb) {
        throw std::out_of_range("orbital index is outside the momentum torus");
    }
    return {idx % N1, idx / N1};
}
