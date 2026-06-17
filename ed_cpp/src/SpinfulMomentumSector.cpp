#include "SpinfulMomentumSector.hpp"

#include "Orbital.hpp"

SpinfulMomentumSector::SpinfulMomentumSector(const SpinfulBasis& basis, int K1, int K2)
    : K1_(mod_int(K1, basis.N1())), K2_(mod_int(K2, basis.N2())) {
    for (const auto& info : basis.states()) {
        if (info.K1 != K1_ || info.K2 != K2_) {
            continue;
        }
        const int idx = static_cast<int>(states_.size());
        states_.push_back(info.state);
        index_of_.emplace(info.state, idx);
    }
}

int SpinfulMomentumSector::K1() const {
    return K1_;
}

int SpinfulMomentumSector::K2() const {
    return K2_;
}

size_t SpinfulMomentumSector::size() const {
    return states_.size();
}

const std::vector<SpinfulState>& SpinfulMomentumSector::states() const {
    return states_;
}

int SpinfulMomentumSector::index_of(const SpinfulState& state) const {
    const auto it = index_of_.find(state);
    if (it == index_of_.end()) {
        return -1;
    }
    return it->second;
}
