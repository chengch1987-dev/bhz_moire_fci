#pragma once

#include <cstdint>

struct OpResult {
    bool valid;
    uint64_t state;
    int sign;
};

bool is_occupied(uint64_t state, int orbital);

int count_occupied_below(uint64_t state, int orbital);

int fermion_parity(uint64_t state, int orbital);

// Invalid operations return valid=false, leave state unchanged, and set sign=0.
OpResult annihilate(uint64_t state, int orbital);

// Invalid operations return valid=false, leave state unchanged, and set sign=0.
OpResult create(uint64_t state, int orbital);

// Applies c_a^\dagger c_b^\dagger c_c c_d exactly right-to-left:
// c_d, then c_c, then c_b^\dagger, then c_a^\dagger.
OpResult apply_two_body(uint64_t state, int a, int b, int c, int d);
