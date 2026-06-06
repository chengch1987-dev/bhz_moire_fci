#include "PhysicalManyBodyOverlap.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <stdexcept>

namespace {

int permutation_parity(const std::vector<int>& values) {
    int inversions = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        for (size_t j = i + 1; j < values.size(); ++j) {
            if (values[i] > values[j]) {
                ++inversions;
            }
        }
    }
    return inversions % 2;
}

}  // namespace

ManyBodyOrbitalLinkResult apply_orbital_link_to_state(
    uint64_t source_state,
    const std::vector<OrbitalLinkTerm>& link_terms
) {
    std::vector<int> source_to_target(link_terms.size(), -1);
    std::vector<std::complex<double>> source_overlap(link_terms.size(), {0.0, 0.0});
    for (const auto& term : link_terms) {
        if (term.source_orb < 0 || term.source_orb >= static_cast<int>(link_terms.size())) {
            throw std::invalid_argument("orbital link term has source outside map size");
        }
        source_to_target[static_cast<size_t>(term.source_orb)] = term.target_orb;
        source_overlap[static_cast<size_t>(term.source_orb)] = term.overlap;
    }

    std::vector<int> mapped_targets;
    std::complex<double> determinant{1.0, 0.0};
    uint64_t target_state = 0;
    for (int orb = 0; orb < static_cast<int>(link_terms.size()); ++orb) {
        if (((source_state >> orb) & uint64_t{1}) == 0) {
            continue;
        }
        const int target = source_to_target[static_cast<size_t>(orb)];
        if (target < 0) {
            throw std::runtime_error("orbital link is missing an occupied source orbital");
        }
        determinant *= source_overlap[static_cast<size_t>(orb)];
        mapped_targets.push_back(target);
        target_state |= (uint64_t{1} << target);
    }
    if (permutation_parity(mapped_targets) != 0) {
        determinant = -determinant;
    }
    return {target_state, determinant};
}

LinkValue physical_determinant_link(
    const ManifoldVectors& left,
    const ManifoldVectors& right,
    const std::vector<uint64_t>& full_basis_states,
    const std::unordered_map<uint64_t, size_t>& full_index,
    const std::vector<OrbitalLinkTerm>& link_terms
) {
    if (left.empty() || right.empty() || left.size() != right.size()) {
        throw std::invalid_argument("physical determinant link requires equally sized nonempty manifolds");
    }
    const size_t q = left.size();
    const size_t dim = full_basis_states.size();
    for (size_t a = 0; a < q; ++a) {
        if (left[a].size() != dim || right[a].size() != dim) {
            throw std::invalid_argument("manifold vector dimension does not match full basis");
        }
    }

    Eigen::MatrixXcd overlap(static_cast<int>(q), static_cast<int>(q));
    overlap.setZero();
    for (size_t source_index = 0; source_index < dim; ++source_index) {
        const auto mapped = apply_orbital_link_to_state(full_basis_states[source_index], link_terms);
        const auto target_it = full_index.find(mapped.target_state);
        if (target_it == full_index.end()) {
            throw std::runtime_error("mapped target state was not found in full basis");
        }
        const size_t target_index = target_it->second;
        for (size_t a = 0; a < q; ++a) {
            const std::complex<double> left_amp = std::conj(left[a][source_index]) * mapped.determinant;
            for (size_t b = 0; b < q; ++b) {
                overlap(static_cast<int>(a), static_cast<int>(b)) += left_amp * right[b][target_index];
            }
        }
    }
    const std::complex<double> det = overlap.determinant();
    const double abs_det = std::abs(det);
    const std::complex<double> unit = abs_det > 0.0 ? det / abs_det : std::complex<double>{1.0, 0.0};
    return {abs_det, std::arg(det), unit};
}
