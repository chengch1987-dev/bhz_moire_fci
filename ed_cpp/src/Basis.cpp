#include "Basis.hpp"

#include "Orbital.hpp"

#include <stdexcept>

FullBasis::FullBasis(int N1, int N2, int Ne)
    : N1_(N1), N2_(N2), Norb_(N1 * N2), Ne_(Ne) {
    if (N1_ <= 0 || N2_ <= 0) {
        throw std::invalid_argument("FullBasis requires positive torus dimensions");
    }
    if (Norb_ <= 0 || Norb_ > 64) {
        throw std::invalid_argument("FullBasis currently requires 1 <= Norb <= 64");
    }
    if (Ne_ < 0 || Ne_ > Norb_) {
        throw std::invalid_argument("FullBasis requires 0 <= Ne <= Norb");
    }
    generate_states();
}

int FullBasis::N1() const {
    return N1_;
}

int FullBasis::N2() const {
    return N2_;
}

int FullBasis::Norb() const {
    return Norb_;
}

int FullBasis::Ne() const {
    return Ne_;
}

const std::vector<BasisStateInfo>& FullBasis::states() const {
    return states_;
}

size_t FullBasis::size() const {
    return states_.size();
}

void FullBasis::generate_states() {
    states_.clear();

    if (Ne_ == 0) {
        states_.push_back(make_state_info(0));
        return;
    }
    if (Ne_ == Norb_) {
        const uint64_t state = Norb_ == 64 ? ~uint64_t{0} : ((uint64_t{1} << Norb_) - 1);
        states_.push_back(make_state_info(state));
        return;
    }

    uint64_t state = (uint64_t{1} << Ne_) - 1;
    const uint64_t limit = Norb_ == 64 ? 0 : (uint64_t{1} << Norb_);

    while (Norb_ == 64 || state < limit) {
        states_.push_back(make_state_info(state));

        const uint64_t c = state & (~state + 1);
        const uint64_t r = state + c;
        if (r == 0) {
            break;
        }
        const uint64_t next = (((r ^ state) >> 2) / c) | r;

        if (Norb_ < 64 && next >= limit) {
            break;
        }
        if (Norb_ == 64 && next <= state) {
            break;
        }
        state = next;
    }
}

BasisStateInfo FullBasis::make_state_info(uint64_t state) const {
    int K1 = 0;
    int K2 = 0;
    for (int idx = 0; idx < Norb_; ++idx) {
        if (((state >> idx) & uint64_t{1}) == 0) {
            continue;
        }
        const auto [k1, k2] = momentum(idx, N1_, N2_);
        K1 = mod_int(K1 + k1, N1_);
        K2 = mod_int(K2 + k2, N2_);
    }
    return {state, K1, K2};
}
