#pragma once

#include <complex>

struct OneBodyTerm {
    int a;
    int b;
    std::complex<double> amplitude;
};

struct TwoBodyTerm {
    int a;
    int b;
    int c;
    int d;
    std::complex<double> amplitude;
};
