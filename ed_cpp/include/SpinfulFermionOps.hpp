#pragma once

#include "SpinfulBasis.hpp"

struct SpinfulOpResult {
    bool valid;
    SpinfulState state;
    int sign;
};

int count_up(SpinfulState state);
int count_down(SpinfulState state);
bool occupied_up(SpinfulState state, int p);
bool occupied_down(SpinfulState state, int p);

// Invalid operations return valid=false, leave state unchanged, and set sign=0.
SpinfulOpResult annihilate_up(SpinfulState state, int p);
SpinfulOpResult create_up(SpinfulState state, int p);
SpinfulOpResult annihilate_down(SpinfulState state, int p);
SpinfulOpResult create_down(SpinfulState state, int p);

// Applies d_p_create,sigma^\dagger d_p_annihilate,sigma right-to-left.
SpinfulOpResult apply_cdagger_c_up(SpinfulState state, int p_create, int p_annihilate);
SpinfulOpResult apply_cdagger_c_down(SpinfulState state, int p_create, int p_annihilate);

// Applies the documented interspin density-transfer monomial
// d_up_create,up^\dagger d_up_annihilate,up
// d_down_create,down^\dagger d_down_annihilate,down
// right-to-left: down annihilation, down creation, up annihilation, up creation.
SpinfulOpResult apply_interspin_density_transfer(
    SpinfulState state,
    int up_create,
    int up_annihilate,
    int down_create,
    int down_annihilate);
