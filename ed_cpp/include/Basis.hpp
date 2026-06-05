#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct BasisStateInfo {
    uint64_t state;
    int K1;
    int K2;
};

class FullBasis {
public:
    FullBasis(int N1, int N2, int Ne);

    int N1() const;
    int N2() const;
    int Norb() const;
    int Ne() const;
    const std::vector<BasisStateInfo>& states() const;

    size_t size() const;

private:
    int N1_;
    int N2_;
    int Norb_;
    int Ne_;
    std::vector<BasisStateInfo> states_;

    void generate_states();
    BasisStateInfo make_state_info(uint64_t state) const;
};
