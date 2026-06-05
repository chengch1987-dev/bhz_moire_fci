#include "FermionOps.hpp"

#include <stdexcept>

namespace {

void validate_orbital(int orbital) {
    if (orbital < 0 || orbital >= 64) {
        throw std::invalid_argument("fermion orbital index must be in [0, 63]");
    }
}

int popcount_u64(uint64_t state) {
    int count = 0;
    while (state != 0) {
        state &= state - 1;
        ++count;
    }
    return count;
}

}  // namespace

bool is_occupied(uint64_t state, int orbital) {
    validate_orbital(orbital);
    return ((state >> orbital) & uint64_t{1}) != 0;
}

int count_occupied_below(uint64_t state, int orbital) {
    validate_orbital(orbital);
    if (orbital == 0) {
        return 0;
    }
    const uint64_t mask = (uint64_t{1} << orbital) - 1;
    return popcount_u64(state & mask);
}

int fermion_parity(uint64_t state, int orbital) {
    return count_occupied_below(state, orbital) % 2 == 0 ? 1 : -1;
}

OpResult annihilate(uint64_t state, int orbital) {
    if (!is_occupied(state, orbital)) {
        return {false, state, 0};
    }
    const int sign = fermion_parity(state, orbital);
    const uint64_t final_state = state & ~(uint64_t{1} << orbital);
    return {true, final_state, sign};
}

OpResult create(uint64_t state, int orbital) {
    if (is_occupied(state, orbital)) {
        return {false, state, 0};
    }
    const int sign = fermion_parity(state, orbital);
    const uint64_t final_state = state | (uint64_t{1} << orbital);
    return {true, final_state, sign};
}

OpResult apply_two_body(uint64_t state, int a, int b, int c, int d) {
    validate_orbital(a);
    validate_orbital(b);
    validate_orbital(c);
    validate_orbital(d);

    const OpResult first = annihilate(state, d);
    if (!first.valid) {
        return {false, first.state, 0};
    }

    const OpResult second = annihilate(first.state, c);
    if (!second.valid) {
        return {false, second.state, 0};
    }

    const OpResult third = create(second.state, b);
    if (!third.valid) {
        return {false, third.state, 0};
    }

    const OpResult fourth = create(third.state, a);
    if (!fourth.valid) {
        return {false, fourth.state, 0};
    }

    return {
        true,
        fourth.state,
        first.sign * second.sign * third.sign * fourth.sign,
    };
}
