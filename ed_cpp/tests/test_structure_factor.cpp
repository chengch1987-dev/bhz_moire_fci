#include "Basis.hpp"
#include "DensityOperatorInput.hpp"
#include "MomentumSector.hpp"
#include "StructureFactor.hpp"

#include <cassert>
#include <cmath>
#include <complex>
#include <string>
#include <vector>

namespace {

std::string data_path(const std::string& filename) {
    return std::string(ED_CPP_TEST_DATA_DIR) + "/" + filename;
}

std::vector<MomentumSector> all_sectors(const FullBasis& basis) {
    std::vector<MomentumSector> sectors;
    for (int K2 = 0; K2 < basis.N2(); ++K2) {
        for (int K1 = 0; K1 < basis.N1(); ++K1) {
            sectors.emplace_back(basis, K1, K2);
        }
    }
    return sectors;
}

void test_structure_factor_is_finite_and_nonnegative() {
    const FullBasis basis(3, 2, 1);
    const auto sectors = all_sectors(basis);
    const auto density_ops = DensityOperatorInput::read_csv(data_path("artificial_density_ops.csv"), basis.Norb());

    const MomentumSector source(basis, 0, 0);
    assert(source.size() == 1);
    const std::vector<std::complex<double>> psi{{1.0, 0.0}};
    const auto points = compute_projected_structure_factor(basis, sectors, 0, 0, psi, density_ops);

    assert(points.size() == density_ops.q_vectors().size());
    for (const auto& point : points) {
        assert(std::isfinite(point.Sq));
        assert(point.Sq >= -1e-14);
    }
}

void test_artificial_q_count_excludes_q0() {
    const auto density_ops = DensityOperatorInput::read_csv(data_path("artificial_density_ops.csv"), 3);
    const auto q_vectors = density_ops.q_vectors();
    assert(q_vectors.size() == 2);
    for (const auto& q : q_vectors) {
        assert(!(q.first == 0 && q.second == 0));
    }
}

}  // namespace

int main() {
    test_structure_factor_is_finite_and_nonnegative();
    test_artificial_q_count_excludes_q0();
    return 0;
}
