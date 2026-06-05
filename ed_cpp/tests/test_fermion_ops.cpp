#include "FermionOps.hpp"

#include <cassert>
#include <cstdint>
#include <stdexcept>

namespace {

struct Amplitude {
    int coeff;
    uint64_t state;
};

int popcount_u64(uint64_t state) {
    int count = 0;
    while (state != 0) {
        state &= state - 1;
        ++count;
    }
    return count;
}

Amplitude as_amplitude(const OpResult& result) {
    if (!result.valid) {
        return {0, 0};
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

Amplitude apply_annihilate_then_annihilate(uint64_t state, int left, int right) {
    const OpResult first = annihilate(state, right);
    if (!first.valid) {
        return {0, 0};
    }
    const OpResult second = annihilate(first.state, left);
    if (!second.valid) {
        return {0, 0};
    }
    return {first.sign * second.sign, second.state};
}

Amplitude apply_create_then_create(uint64_t state, int left, int right) {
    const OpResult first = create(state, right);
    if (!first.valid) {
        return {0, 0};
    }
    const OpResult second = create(first.state, left);
    if (!second.valid) {
        return {0, 0};
    }
    return {first.sign * second.sign, second.state};
}

Amplitude apply_annihilate_then_create(uint64_t state, int annihilator, int creator) {
    const OpResult first = create(state, creator);
    if (!first.valid) {
        return {0, 0};
    }
    const OpResult second = annihilate(first.state, annihilator);
    if (!second.valid) {
        return {0, 0};
    }
    return {first.sign * second.sign, second.state};
}

Amplitude apply_create_then_annihilate(uint64_t state, int creator, int annihilator) {
    const OpResult first = annihilate(state, annihilator);
    if (!first.valid) {
        return {0, 0};
    }
    const OpResult second = create(first.state, creator);
    if (!second.valid) {
        return {0, 0};
    }
    return {first.sign * second.sign, second.state};
}

OpResult sequential_two_body(uint64_t state, int a, int b, int c, int d) {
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
    return {true, fourth.state, first.sign * second.sign * third.sign * fourth.sign};
}

void test_occupation() {
    const uint64_t state = 0b10110;
    assert(!is_occupied(state, 0));
    assert(is_occupied(state, 1));
    assert(is_occupied(state, 2));
    assert(!is_occupied(state, 3));
    assert(is_occupied(state, 4));
}

void test_count_occupied_below() {
    const uint64_t state = 0b10110;
    assert(count_occupied_below(state, 0) == 0);
    assert(count_occupied_below(state, 1) == 0);
    assert(count_occupied_below(state, 2) == 1);
    assert(count_occupied_below(state, 3) == 2);
    assert(count_occupied_below(state, 4) == 2);
    assert(fermion_parity(state, 4) == 1);
    assert(fermion_parity(state, 3) == 1);
    assert(fermion_parity(state, 2) == -1);
}

void test_creation_annihilation() {
    const uint64_t state = 0b10110;

    const OpResult bad_annihilate = annihilate(state, 0);
    assert(!bad_annihilate.valid);
    assert(bad_annihilate.state == state);
    assert(bad_annihilate.sign == 0);

    const OpResult bad_create = create(state, 1);
    assert(!bad_create.valid);
    assert(bad_create.state == state);
    assert(bad_create.sign == 0);

    const OpResult created = create(state, 3);
    assert(created.valid);
    assert(created.state == 0b11110);
    assert(created.sign == 1);

    const OpResult annihilated = annihilate(created.state, 3);
    assert(annihilated.valid);
    assert(annihilated.state == state);
    assert(annihilated.sign == 1);

    const OpResult removed = annihilate(state, 4);
    assert(removed.valid);
    assert(removed.state == 0b00110);
    assert(removed.sign == 1);
}

void test_canonical_anticommutation() {
    constexpr int Norb = 6;
    constexpr uint64_t NumStates = uint64_t{1} << Norb;

    for (uint64_t state = 0; state < NumStates; ++state) {
        for (int i = 0; i < Norb; ++i) {
            for (int j = 0; j < Norb; ++j) {
                if (i != j) {
                    const Amplitude ci_cj = apply_annihilate_then_annihilate(state, i, j);
                    const Amplitude cj_ci = apply_annihilate_then_annihilate(state, j, i);
                    assert_negative(ci_cj, cj_ci);

                    const Amplitude cdi_cdj = apply_create_then_create(state, i, j);
                    const Amplitude cdj_cdi = apply_create_then_create(state, j, i);
                    assert_negative(cdi_cdj, cdj_cdi);

                    const Amplitude ci_cdj = apply_annihilate_then_create(state, i, j);
                    const Amplitude cdj_ci = apply_create_then_annihilate(state, j, i);
                    assert_negative(ci_cdj, cdj_ci);
                } else {
                    const Amplitude ci_cdi = apply_annihilate_then_create(state, i, i);
                    const Amplitude cdi_ci = apply_create_then_annihilate(state, i, i);

                    int identity_coeff = 0;
                    uint64_t identity_state = state;
                    if (ci_cdi.coeff != 0) {
                        assert(ci_cdi.state == state);
                        identity_coeff += ci_cdi.coeff;
                    }
                    if (cdi_ci.coeff != 0) {
                        assert(cdi_ci.state == state);
                        identity_coeff += cdi_ci.coeff;
                    }
                    assert(identity_state == state);
                    assert(identity_coeff == 1);
                }
            }
        }
    }
}

void test_two_body() {
    const uint64_t state = (uint64_t{1} << 0) | (uint64_t{1} << 3);
    const OpResult result = apply_two_body(state, 1, 2, 3, 0);
    assert(result.valid);
    assert(result.state == ((uint64_t{1} << 1) | (uint64_t{1} << 2)));
    // c_0 gives +, c_3 on {3} gives +, c_2^dag on empty gives +,
    // c_1^dag on {2} gives +, so the total sign is +1.
    assert(result.sign == 1);

    const OpResult invalid = apply_two_body(state, 1, 2, 2, 0);
    assert(!invalid.valid);
    assert(invalid.sign == 0);

    constexpr int Norb = 6;
    constexpr uint64_t NumStates = uint64_t{1} << Norb;
    for (uint64_t s = 0; s < NumStates; ++s) {
        for (int a = 0; a < Norb; ++a) {
            for (int b = 0; b < Norb; ++b) {
                for (int c = 0; c < Norb; ++c) {
                    for (int d = 0; d < Norb; ++d) {
                        const OpResult direct = apply_two_body(s, a, b, c, d);
                        const OpResult sequential = sequential_two_body(s, a, b, c, d);
                        assert(direct.valid == sequential.valid);
                        assert(direct.state == sequential.state);
                        assert(direct.sign == sequential.sign);
                        if (direct.valid) {
                            assert(popcount_u64(direct.state) == popcount_u64(s));
                        }
                    }
                }
            }
        }
    }
}

void test_invalid_orbitals() {
    const uint64_t state = 0b10110;

    try {
        (void)is_occupied(state, -1);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)is_occupied(state, 64);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)count_occupied_below(state, -1);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)count_occupied_below(state, 64);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)fermion_parity(state, -1);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)fermion_parity(state, 64);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)annihilate(state, -1);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)annihilate(state, 64);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)create(state, -1);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)create(state, 64);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)apply_two_body(state, -1, 2, 3, 0);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)apply_two_body(state, 1, 64, 3, 0);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)apply_two_body(state, 1, 2, -1, 0);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)apply_two_body(state, 1, 2, 3, 64);
        assert(false);
    } catch (const std::invalid_argument&) {
    }
}

}  // namespace

int main() {
    test_occupation();
    test_count_occupied_below();
    test_creation_annihilation();
    test_canonical_anticommutation();
    test_two_body();
    test_invalid_orbitals();
    return 0;
}
