#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct SpinfulState {
    uint64_t up;
    uint64_t down;

    bool operator==(const SpinfulState& other) const {
        return up == other.up && down == other.down;
    }

    bool operator!=(const SpinfulState& other) const {
        return !(*this == other);
    }
};

struct SpinfulStateHash {
    size_t operator()(const SpinfulState& state) const;
};

struct SpinfulBasisStateInfo {
    SpinfulState state;
    int K1;
    int K2;
};

class SpinfulBasis {
public:
    SpinfulBasis(int N1, int N2, int Nup, int Ndown);

    int N1() const;
    int N2() const;
    int Norb() const;
    int Nup() const;
    int Ndown() const;
    const std::vector<SpinfulBasisStateInfo>& states() const;

    size_t size() const;

private:
    int N1_;
    int N2_;
    int Norb_;
    int Nup_;
    int Ndown_;
    std::vector<SpinfulBasisStateInfo> states_;

    void generate_states();
};
