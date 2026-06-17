#include "SpinfulFermionOps.hpp"

#include "FermionOps.hpp"

namespace {

int multiply_signs(int a, int b) {
    return a * b;
}

SpinfulOpResult invalid_result(SpinfulState state) {
    return {false, state, 0};
}

}  // namespace

int count_up(SpinfulState state) {
    int count = 0;
    uint64_t bits = state.up;
    while (bits != 0) {
        bits &= bits - 1;
        ++count;
    }
    return count;
}

int count_down(SpinfulState state) {
    int count = 0;
    uint64_t bits = state.down;
    while (bits != 0) {
        bits &= bits - 1;
        ++count;
    }
    return count;
}

bool occupied_up(SpinfulState state, int p) {
    return is_occupied(state.up, p);
}

bool occupied_down(SpinfulState state, int p) {
    return is_occupied(state.down, p);
}

SpinfulOpResult annihilate_up(SpinfulState state, int p) {
    const OpResult result = annihilate(state.up, p);
    if (!result.valid) {
        return invalid_result(state);
    }
    return {true, {result.state, state.down}, result.sign};
}

SpinfulOpResult create_up(SpinfulState state, int p) {
    const OpResult result = create(state.up, p);
    if (!result.valid) {
        return invalid_result(state);
    }
    return {true, {result.state, state.down}, result.sign};
}

SpinfulOpResult annihilate_down(SpinfulState state, int p) {
    const OpResult result = annihilate(state.down, p);
    if (!result.valid) {
        return invalid_result(state);
    }
    // Canonical spinful states are ordered as all up creation operators first,
    // then all down creation operators, each spin block in increasing orbital
    // order. A down operator must cross every occupied up orbital, so its sign
    // is (-1)^(N_up + N_down,<p).
    const int spinful_sign = (count_up(state) % 2 == 0 ? 1 : -1) * result.sign;
    return {true, {state.up, result.state}, spinful_sign};
}

SpinfulOpResult create_down(SpinfulState state, int p) {
    const OpResult result = create(state.down, p);
    if (!result.valid) {
        return invalid_result(state);
    }
    // See annihilate_down for the canonical up-before-down ordering convention.
    const int spinful_sign = (count_up(state) % 2 == 0 ? 1 : -1) * result.sign;
    return {true, {state.up, result.state}, spinful_sign};
}

SpinfulOpResult apply_cdagger_c_up(SpinfulState state, int p_create, int p_annihilate) {
    const SpinfulOpResult first = annihilate_up(state, p_annihilate);
    if (!first.valid) {
        return invalid_result(state);
    }
    const SpinfulOpResult second = create_up(first.state, p_create);
    if (!second.valid) {
        return invalid_result(state);
    }
    return {true, second.state, multiply_signs(first.sign, second.sign)};
}

SpinfulOpResult apply_cdagger_c_down(SpinfulState state, int p_create, int p_annihilate) {
    const SpinfulOpResult first = annihilate_down(state, p_annihilate);
    if (!first.valid) {
        return invalid_result(state);
    }
    const SpinfulOpResult second = create_down(first.state, p_create);
    if (!second.valid) {
        return invalid_result(state);
    }
    return {true, second.state, multiply_signs(first.sign, second.sign)};
}

SpinfulOpResult apply_interspin_density_transfer(
    SpinfulState state,
    int up_create,
    int up_annihilate,
    int down_create,
    int down_annihilate) {
    // Implements d_uc,up^\dagger d_ua,up d_dc,down^\dagger d_da,down.
    // Operators act right-to-left in this fixed order:
    // d_da,down; d_dc,down^\dagger; d_ua,up; d_uc,up^\dagger.
    const SpinfulOpResult first = annihilate_down(state, down_annihilate);
    if (!first.valid) {
        return invalid_result(state);
    }
    const SpinfulOpResult second = create_down(first.state, down_create);
    if (!second.valid) {
        return invalid_result(state);
    }
    const SpinfulOpResult third = annihilate_up(second.state, up_annihilate);
    if (!third.valid) {
        return invalid_result(state);
    }
    const SpinfulOpResult fourth = create_up(third.state, up_create);
    if (!fourth.valid) {
        return invalid_result(state);
    }

    return {
        true,
        fourth.state,
        first.sign * second.sign * third.sign * fourth.sign,
    };
}
