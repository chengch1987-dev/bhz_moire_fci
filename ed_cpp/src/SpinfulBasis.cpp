#include "SpinfulBasis.hpp"

#include "Basis.hpp"
#include "Orbital.hpp"

#include <functional>
#include <stdexcept>

size_t SpinfulStateHash::operator()(const SpinfulState& state) const {
    const size_t up_hash = std::hash<uint64_t>{}(state.up);
    const size_t down_hash = std::hash<uint64_t>{}(state.down);
    return up_hash ^ (down_hash + 0x9e3779b97f4a7c15ULL + (up_hash << 6) + (up_hash >> 2));
}

SpinfulBasis::SpinfulBasis(int N1, int N2, int Nup, int Ndown)
    : N1_(N1), N2_(N2), Norb_(N1 * N2), Nup_(Nup), Ndown_(Ndown) {
    if (N1_ <= 0 || N2_ <= 0) {
        throw std::invalid_argument("SpinfulBasis requires positive torus dimensions");
    }
    if (Norb_ <= 0 || Norb_ > 64) {
        throw std::invalid_argument("SpinfulBasis currently requires 1 <= Norb <= 64");
    }
    if (Nup_ < 0 || Nup_ > Norb_ || Ndown_ < 0 || Ndown_ > Norb_) {
        throw std::invalid_argument("SpinfulBasis requires 0 <= Nup,Ndown <= Norb");
    }
    generate_states();
}

int SpinfulBasis::N1() const {
    return N1_;
}

int SpinfulBasis::N2() const {
    return N2_;
}

int SpinfulBasis::Norb() const {
    return Norb_;
}

int SpinfulBasis::Nup() const {
    return Nup_;
}

int SpinfulBasis::Ndown() const {
    return Ndown_;
}

const std::vector<SpinfulBasisStateInfo>& SpinfulBasis::states() const {
    return states_;
}

size_t SpinfulBasis::size() const {
    return states_.size();
}

void SpinfulBasis::generate_states() {
    states_.clear();

    const FullBasis up_basis(N1_, N2_, Nup_);
    const FullBasis down_basis(N1_, N2_, Ndown_);
    states_.reserve(up_basis.size() * down_basis.size());

    // Canonical spinful ordering is all up creation operators first, then all
    // down creation operators; each spin sector uses increasing orbital order.
    for (const auto& up_info : up_basis.states()) {
        for (const auto& down_info : down_basis.states()) {
            const int K1 = mod_int(up_info.K1 + down_info.K1, N1_);
            const int K2 = mod_int(up_info.K2 + down_info.K2, N2_);
            states_.push_back({{up_info.state, down_info.state}, K1, K2});
        }
    }
}
