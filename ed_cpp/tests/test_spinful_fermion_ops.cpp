#include "SpinfulFermionOps.hpp"

#include <cassert>
#include <cstdint>

namespace {

uint64_t bit(int p) {
    return uint64_t{1} << p;
}

SpinfulState example_state() {
    return {bit(0) | bit(2), bit(1) | bit(3)};
}

struct Amplitude {
    int coeff;
    SpinfulState state;
};

Amplitude as_amplitude(const SpinfulOpResult& result) {
    if (!result.valid) {
        return {0, {0, 0}};
    }
    return {result.sign, result.state};
}

void assert_negative(const Amplitude& lhs, const Amplitude& rhs) {
    if (lhs.coeff == 0 || rhs.coeff == 0) {
        assert(lhs.coeff == 0);
        assert(rhs.coeff == 0);
        return;
    }
    assert(lhs.state == rhs.state);
    assert(lhs.coeff == -rhs.coeff);
}

Amplitude apply_annihilate_up_then_annihilate_down(SpinfulState state, int up_p, int down_p) {
    const SpinfulOpResult first = annihilate_down(state, down_p);
    if (!first.valid) {
        return {0, {0, 0}};
    }
    const SpinfulOpResult second = annihilate_up(first.state, up_p);
    if (!second.valid) {
        return {0, {0, 0}};
    }
    return {first.sign * second.sign, second.state};
}

Amplitude apply_annihilate_down_then_annihilate_up(SpinfulState state, int down_p, int up_p) {
    const SpinfulOpResult first = annihilate_up(state, up_p);
    if (!first.valid) {
        return {0, {0, 0}};
    }
    const SpinfulOpResult second = annihilate_down(first.state, down_p);
    if (!second.valid) {
        return {0, {0, 0}};
    }
    return {first.sign * second.sign, second.state};
}

Amplitude apply_create_up_then_annihilate_down(SpinfulState state, int up_p, int down_p) {
    const SpinfulOpResult first = annihilate_down(state, down_p);
    if (!first.valid) {
        return {0, {0, 0}};
    }
    const SpinfulOpResult second = create_up(first.state, up_p);
    if (!second.valid) {
        return {0, {0, 0}};
    }
    return {first.sign * second.sign, second.state};
}

Amplitude apply_annihilate_down_then_create_up(SpinfulState state, int down_p, int up_p) {
    const SpinfulOpResult first = create_up(state, up_p);
    if (!first.valid) {
        return {0, {0, 0}};
    }
    const SpinfulOpResult second = annihilate_down(first.state, down_p);
    if (!second.valid) {
        return {0, {0, 0}};
    }
    return {first.sign * second.sign, second.state};
}

void test_counts_and_occupation() {
    const SpinfulState state = example_state();
    assert(count_up(state) == 2);
    assert(count_down(state) == 2);
    assert(occupied_up(state, 0));
    assert(!occupied_up(state, 1));
    assert(occupied_up(state, 2));
    assert(!occupied_down(state, 0));
    assert(occupied_down(state, 1));
    assert(occupied_down(state, 3));
}

void test_single_up_operators() {
    const SpinfulState state = example_state();

    const SpinfulOpResult remove_0 = annihilate_up(state, 0);
    assert(remove_0.valid);
    assert(remove_0.state == SpinfulState({bit(2), state.down}));
    assert(remove_0.sign == 1);

    const SpinfulOpResult remove_2 = annihilate_up(state, 2);
    assert(remove_2.valid);
    assert(remove_2.state == SpinfulState({bit(0), state.down}));
    assert(remove_2.sign == -1);

    const SpinfulOpResult bad_remove = annihilate_up(state, 1);
    assert(!bad_remove.valid);
    assert(bad_remove.state == state);
    assert(bad_remove.sign == 0);

    const SpinfulOpResult create_1 = create_up(state, 1);
    assert(create_1.valid);
    assert(create_1.state == SpinfulState({state.up | bit(1), state.down}));
    assert(create_1.sign == -1);

    const SpinfulOpResult bad_create = create_up(state, 2);
    assert(!bad_create.valid);
    assert(bad_create.state == state);
    assert(bad_create.sign == 0);
}

void test_single_down_operators_include_up_count() {
    const SpinfulState state = example_state();

    const SpinfulOpResult remove_1 = annihilate_down(state, 1);
    assert(remove_1.valid);
    assert(remove_1.state == SpinfulState({state.up, bit(3)}));
    assert(remove_1.sign == 1);

    const SpinfulOpResult remove_3 = annihilate_down(state, 3);
    assert(remove_3.valid);
    assert(remove_3.state == SpinfulState({state.up, bit(1)}));
    assert(remove_3.sign == -1);

    const SpinfulOpResult create_0 = create_down(state, 0);
    assert(create_0.valid);
    assert(create_0.state == SpinfulState({state.up, state.down | bit(0)}));
    assert(create_0.sign == 1);

    const SpinfulOpResult create_2 = create_down(state, 2);
    assert(create_2.valid);
    assert(create_2.state == SpinfulState({state.up, state.down | bit(2)}));
    assert(create_2.sign == -1);

    const SpinfulOpResult bad_create = create_down(state, 3);
    assert(!bad_create.valid);
    assert(bad_create.state == state);
    assert(bad_create.sign == 0);
}

void test_mixed_spin_anticommutation() {
    const SpinfulState state = example_state();

    const Amplitude up_down = apply_annihilate_up_then_annihilate_down(state, 0, 1);
    const Amplitude down_up = apply_annihilate_down_then_annihilate_up(state, 1, 0);
    assert_negative(up_down, down_up);

    const SpinfulState mixed_state = {bit(2), bit(1) | bit(3)};
    const Amplitude create_up_remove_down =
        apply_create_up_then_annihilate_down(mixed_state, 0, 1);
    const Amplitude remove_down_create_up =
        apply_annihilate_down_then_create_up(mixed_state, 1, 0);
    assert_negative(create_up_remove_down, remove_down_create_up);
}

void test_same_spin_one_body() {
    const SpinfulState state = example_state();

    const SpinfulOpResult up_hop = apply_cdagger_c_up(state, 1, 2);
    assert(up_hop.valid);
    assert(up_hop.state == SpinfulState({bit(0) | bit(1), state.down}));
    assert(up_hop.sign == 1);
    assert(count_up(up_hop.state) == count_up(state));
    assert(count_down(up_hop.state) == count_down(state));

    const SpinfulOpResult down_hop = apply_cdagger_c_down(state, 2, 3);
    assert(down_hop.valid);
    assert(down_hop.state == SpinfulState({state.up, bit(1) | bit(2)}));
    assert(down_hop.sign == 1);
    assert(count_up(down_hop.state) == count_up(state));
    assert(count_down(down_hop.state) == count_down(state));

    const SpinfulOpResult invalid_up = apply_cdagger_c_up(state, 1, 1);
    assert(!invalid_up.valid);
    assert(invalid_up.sign == 0);

    const SpinfulOpResult invalid_up_late_create = apply_cdagger_c_up(state, 0, 2);
    assert(!invalid_up_late_create.valid);
    assert(invalid_up_late_create.state == state);
    assert(invalid_up_late_create.sign == 0);

    const SpinfulOpResult invalid_down_late_create = apply_cdagger_c_down(state, 1, 3);
    assert(!invalid_down_late_create.valid);
    assert(invalid_down_late_create.state == state);
    assert(invalid_down_late_create.sign == 0);
}

void test_diagonal_density() {
    const SpinfulState state = example_state();

    const SpinfulOpResult n_up = apply_cdagger_c_up(state, 2, 2);
    assert(n_up.valid);
    assert(n_up.state == state);
    assert(n_up.sign == 1);

    const SpinfulOpResult n_down = apply_cdagger_c_down(state, 3, 3);
    assert(n_down.valid);
    assert(n_down.state == state);
    assert(n_down.sign == 1);

    const SpinfulOpResult empty_up = apply_cdagger_c_up(state, 1, 1);
    assert(!empty_up.valid);
    assert(empty_up.sign == 0);

    const SpinfulOpResult empty_down = apply_cdagger_c_down(state, 0, 0);
    assert(!empty_down.valid);
    assert(empty_down.sign == 0);
}

void test_interspin_density_transfer() {
    const SpinfulState state = example_state();

    const SpinfulOpResult transfer = apply_interspin_density_transfer(state, 1, 2, 2, 3);
    assert(transfer.valid);
    assert(transfer.state == SpinfulState({bit(0) | bit(1), bit(1) | bit(2)}));
    assert(transfer.sign == 1);
    assert(count_up(transfer.state) == count_up(state));
    assert(count_down(transfer.state) == count_down(state));

    const SpinfulOpResult bad_annihilate =
        apply_interspin_density_transfer(state, 1, 1, 2, 3);
    assert(!bad_annihilate.valid);
    assert(bad_annihilate.state == state);
    assert(bad_annihilate.sign == 0);

    const SpinfulOpResult bad_create = apply_interspin_density_transfer(state, 0, 2, 2, 3);
    assert(!bad_create.valid);
    assert(bad_create.state == state);
    assert(bad_create.sign == 0);
}

}  // namespace

int main() {
    test_counts_and_occupation();
    test_single_up_operators();
    test_single_down_operators_include_up_count();
    test_mixed_spin_anticommutation();
    test_same_spin_one_body();
    test_diagonal_density();
    test_interspin_density_transfer();

    return 0;
}
