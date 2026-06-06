#include "ManyBodyChern.hpp"

#include <Eigen/Dense>

#include <cmath>
#include <stdexcept>

std::unordered_map<uint64_t, size_t> build_full_basis_index(const FullBasis& basis) {
    std::unordered_map<uint64_t, size_t> index;
    index.reserve(basis.states().size());
    for (size_t i = 0; i < basis.states().size(); ++i) {
        index.emplace(basis.states()[i].state, i);
    }
    return index;
}

ComplexVector embed_sector_vector(
    const MomentumSector& sector,
    const ComplexVector& sector_vector,
    size_t full_dim,
    const std::unordered_map<uint64_t, size_t>& full_index
) {
    if (sector_vector.size() != sector.size()) {
        throw std::invalid_argument("sector vector size does not match momentum-sector dimension");
    }
    ComplexVector embedded(full_dim, std::complex<double>{0.0, 0.0});
    for (size_t i = 0; i < sector.states().size(); ++i) {
        const auto it = full_index.find(sector.states()[i]);
        if (it == full_index.end()) {
            throw std::runtime_error("sector state was not found in full basis");
        }
        embedded[it->second] = sector_vector[i];
    }
    return embedded;
}

double vector_norm(const ComplexVector& vector) {
    double norm2 = 0.0;
    for (const auto& value : vector) {
        norm2 += std::norm(value);
    }
    return std::sqrt(norm2);
}

LinkValue determinant_link(const ManifoldVectors& left, const ManifoldVectors& right) {
    if (left.empty() || right.empty() || left.size() != right.size()) {
        throw std::invalid_argument("determinant link requires equally sized nonempty manifolds");
    }
    const size_t q = left.size();
    const size_t dim = left[0].size();
    for (size_t a = 0; a < q; ++a) {
        if (left[a].size() != dim || right[a].size() != dim) {
            throw std::invalid_argument("all manifold vectors must have the same full-basis dimension");
        }
    }

    Eigen::MatrixXcd overlap(static_cast<int>(q), static_cast<int>(q));
    for (size_t a = 0; a < q; ++a) {
        for (size_t b = 0; b < q; ++b) {
            std::complex<double> value{0.0, 0.0};
            for (size_t row = 0; row < dim; ++row) {
                value += std::conj(left[a][row]) * right[b][row];
            }
            overlap(static_cast<int>(a), static_cast<int>(b)) = value;
        }
    }
    const std::complex<double> det = overlap.determinant();
    const double abs_det = std::abs(det);
    const std::complex<double> unit = abs_det > 0.0 ? det / abs_det : std::complex<double>{1.0, 0.0};
    return {abs_det, std::arg(det), unit};
}

double plaquette_phase(const LinkValue& U1, const LinkValue& U2_at_e1, const LinkValue& U1_at_e2, const LinkValue& U2) {
    const std::complex<double> product = U1.unit_det * U2_at_e1.unit_det * std::conj(U1_at_e2.unit_det) * std::conj(U2.unit_det);
    return std::arg(product);
}

double sum_chern_from_plaquettes(const std::vector<PlaquetteValue>& plaquettes) {
    constexpr double pi = 3.141592653589793238462643383279502884;
    double phase_sum = 0.0;
    for (const auto& plaquette : plaquettes) {
        phase_sum += plaquette.berry_phase;
    }
    return phase_sum / (2.0 * pi);
}
