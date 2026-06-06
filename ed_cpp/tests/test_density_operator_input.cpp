#include "DensityOperatorInput.hpp"

#include <cassert>
#include <complex>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {

std::string data_path(const std::string& filename) {
    return std::string(ED_CPP_TEST_DATA_DIR) + "/" + filename;
}

void test_read_artificial_density_file() {
    const auto input = DensityOperatorInput::read_csv(data_path("artificial_density_ops.csv"), 3);
    const auto q_vectors = input.q_vectors();
    assert(q_vectors.size() == 2);

    const auto terms_10 = input.terms_for_q(1, 0);
    assert(terms_10.size() == 2);
    assert(terms_10[0].a == 1);
    assert(terms_10[0].b == 0);
    assert(std::abs(terms_10[0].amplitude - std::complex<double>{1.0, 0.0}) < 1e-14);
    assert(terms_10[1].a == 2);
    assert(terms_10[1].b == 1);
    assert(std::abs(terms_10[1].amplitude - std::complex<double>{0.0, 1.0}) < 1e-14);

    const auto terms_01 = input.terms_for_q(0, 1);
    assert(terms_01.size() == 1);
    assert(terms_01[0].a == 2);
    assert(terms_01[0].b == 0);
    assert(std::abs(terms_01[0].amplitude - std::complex<double>{0.5, 0.0}) < 1e-14);
}

void test_invalid_Norb_throws() {
    bool threw = false;
    try {
        (void)DensityOperatorInput::read_csv(data_path("artificial_density_ops.csv"), 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    test_read_artificial_density_file();
    test_invalid_Norb_throws();
    return 0;
}
