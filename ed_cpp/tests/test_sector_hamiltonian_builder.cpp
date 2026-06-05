#include "Basis.hpp"
#include "FermionOps.hpp"
#include "HamiltonianTerms.hpp"
#include "MomentumSector.hpp"
#include "Orbital.hpp"
#include "SectorHamiltonianBuilder.hpp"

#include <cassert>
#include <complex>
#include <stdexcept>
#include <vector>

namespace {

using Complex = std::complex<double>;

Complex dense_get(const std::vector<Complex>& dense, int n, int row, int col) {
    assert(row >= 0 && row < n);
    assert(col >= 0 && col < n);
    return dense[static_cast<size_t>(row) * static_cast<size_t>(n) + static_cast<size_t>(col)];
}

bool close_complex(Complex lhs, Complex rhs, double tol = 1e-12) {
    return std::abs(lhs - rhs) <= tol;
}

int popcount_u64(uint64_t state) {
    int count = 0;
    while (state != 0) {
        state &= state - 1;
        ++count;
    }
    return count;
}

bool is_hermitian(const std::vector<Complex>& dense, int n, double tol) {
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            if (std::abs(dense_get(dense, n, row, col) - std::conj(dense_get(dense, n, col, row))) >= tol) {
                return false;
            }
        }
    }
    return true;
}

std::vector<Complex> apply_terms_matrix_free(
    const MomentumSector& sector,
    const std::vector<OneBodyTerm>& one_body_terms,
    const std::vector<TwoBodyTerm>& two_body_terms,
    const std::vector<Complex>& vector
) {
    assert(vector.size() == sector.size());
    std::vector<Complex> result(sector.size(), {0.0, 0.0});

    for (size_t col = 0; col < sector.states().size(); ++col) {
        const uint64_t state = sector.states()[col];
        const Complex source = vector[col];

        for (const auto& term : one_body_terms) {
            const OpResult ann = annihilate(state, term.b);
            if (!ann.valid) {
                continue;
            }
            const OpResult cre = create(ann.state, term.a);
            if (!cre.valid) {
                continue;
            }
            const int row = sector.index_of(cre.state);
            if (row >= 0) {
                result[static_cast<size_t>(row)] +=
                    term.amplitude * static_cast<double>(ann.sign * cre.sign) * source;
            }
        }

        for (const auto& term : two_body_terms) {
            const OpResult applied = apply_two_body(state, term.a, term.b, term.c, term.d);
            if (!applied.valid) {
                continue;
            }
            const int row = sector.index_of(applied.state);
            if (row >= 0) {
                result[static_cast<size_t>(row)] += term.amplitude * static_cast<double>(applied.sign) * source;
            }
        }
    }

    return result;
}

std::vector<Complex> dense_matvec(const std::vector<Complex>& dense, int n, const std::vector<Complex>& vector) {
    assert(vector.size() == static_cast<size_t>(n));
    std::vector<Complex> result(static_cast<size_t>(n), {0.0, 0.0});
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            result[static_cast<size_t>(row)] += dense_get(dense, n, row, col) * vector[static_cast<size_t>(col)];
        }
    }
    return result;
}

std::vector<OneBodyTerm> number_terms(const std::vector<double>& eps) {
    std::vector<OneBodyTerm> terms;
    for (int i = 0; i < static_cast<int>(eps.size()); ++i) {
        terms.push_back({i, i, {eps[static_cast<size_t>(i)], 0.0}});
    }
    return terms;
}

double number_energy(uint64_t state, const std::vector<double>& eps) {
    double energy = 0.0;
    for (int i = 0; i < static_cast<int>(eps.size()); ++i) {
        if (is_occupied(state, i)) {
            energy += eps[static_cast<size_t>(i)];
        }
    }
    return energy;
}

void compare_matrix_free(
    const MomentumSector& sector,
    const std::vector<OneBodyTerm>& one_body_terms,
    const std::vector<TwoBodyTerm>& two_body_terms,
    const std::vector<Complex>& dense
) {
    std::vector<Complex> vector(sector.size());
    for (size_t i = 0; i < vector.size(); ++i) {
        vector[i] = {0.25 + static_cast<double>(i), -0.5 + 0.125 * static_cast<double>(i)};
    }

    const auto direct = apply_terms_matrix_free(sector, one_body_terms, two_body_terms, vector);
    const auto from_dense = dense_matvec(dense, static_cast<int>(sector.size()), vector);
    for (size_t i = 0; i < direct.size(); ++i) {
        assert(close_complex(direct[i], from_dense[i]));
    }
}

void test_diagonal_number_operator() {
    const int N1 = 3;
    const int N2 = 2;
    const int Ne = 2;
    const int Norb = N1 * N2;
    const std::vector<double> eps = {0.5, -1.0, 2.0, 0.25, -0.75, 1.5};
    const auto terms = number_terms(eps);
    const FullBasis basis(N1, N2, Ne);

    for (int K2 = 0; K2 < N2; ++K2) {
        for (int K1 = 0; K1 < N1; ++K1) {
            const MomentumSector sector(basis, K1, K2);
            const SectorHamiltonianBuilder builder(sector, Norb);
            const auto matrix = builder.build_sparse(terms, {});
            const auto dense = matrix.to_dense_row_major();
            const int n = static_cast<int>(sector.size());

            for (int row = 0; row < n; ++row) {
                for (int col = 0; col < n; ++col) {
                    const Complex value = dense_get(dense, n, row, col);
                    if (row == col) {
                        assert(close_complex(value, {number_energy(sector.states()[static_cast<size_t>(col)], eps), 0.0}));
                    } else {
                        assert(close_complex(value, {0.0, 0.0}));
                    }
                }
            }
            compare_matrix_free(sector, terms, {}, dense);
        }
    }
}

void test_one_body_hopping() {
    const FullBasis basis(4, 1, 1);
    const MomentumSector sector(basis, 1, 0);
    const int Norb = 4;
    const std::vector<OneBodyTerm> terms = {
        {1, 0, {2.0, 0.5}},
        {0, 1, {2.0, -0.5}},
    };

    const SectorHamiltonianBuilder builder(sector, Norb);
    const auto matrix = builder.build_sparse(terms, {});
    const auto dense = matrix.to_dense_row_major();

    assert(sector.size() == 1);
    assert(close_complex(dense_get(dense, 1, 0, 0), {0.0, 0.0}));
    compare_matrix_free(sector, terms, {}, dense);

    const MomentumSector mixed_sector(basis, 0, 0);
    const SectorHamiltonianBuilder mixed_builder(mixed_sector, Norb);
    const auto skipped = mixed_builder.build_sparse(terms, {});
    assert(skipped.entries().empty());
}

void test_density_density() {
    const int N1 = 3;
    const int N2 = 2;
    const int Ne = 2;
    const int Norb = N1 * N2;
    const int i = 1;
    const int j = 4;
    const FullBasis basis(N1, N2, Ne);
    const MomentumSector sector(basis, 2, 1);

    // For i != j, c_i^dag c_j^dag c_j c_i equals n_i n_j with sign +1
    // on states where both i and j are occupied.
    const std::vector<TwoBodyTerm> terms = {{i, j, j, i, {1.0, 0.0}}};
    const SectorHamiltonianBuilder builder(sector, Norb);
    const auto matrix = builder.build_sparse({}, terms);
    const auto dense = matrix.to_dense_row_major();
    const int n = static_cast<int>(sector.size());

    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            const Complex value = dense_get(dense, n, row, col);
            if (row == col) {
                const uint64_t state = sector.states()[static_cast<size_t>(col)];
                const double expected = is_occupied(state, i) && is_occupied(state, j) ? 1.0 : 0.0;
                assert(close_complex(value, {expected, 0.0}));
            } else {
                assert(close_complex(value, {0.0, 0.0}));
            }
        }
    }
    compare_matrix_free(sector, {}, terms, dense);
}

void test_two_body_scattering_and_hermiticity() {
    const int N1 = 4;
    const int N2 = 1;
    const int Ne = 2;
    const int Norb = 4;
    const FullBasis basis(N1, N2, Ne);
    const MomentumSector sector(basis, 3, 0);

    const int a = 1;
    const int b = 2;
    const int c = 3;
    const int d = 0;
    const Complex amplitude = {0.75, 0.25};
    const std::vector<TwoBodyTerm> terms = {
        {a, b, c, d, amplitude},
        {d, c, b, a, std::conj(amplitude)},
    };

    const SectorHamiltonianBuilder builder(sector, Norb);
    const auto matrix = builder.build_sparse({}, terms);
    const auto dense = matrix.to_dense_row_major();
    const int n = static_cast<int>(sector.size());
    assert(n == 2);
    assert(is_hermitian(dense, n, 1e-12));

    const uint64_t state_initial = (uint64_t{1} << 0) | (uint64_t{1} << 3);
    const uint64_t state_final = (uint64_t{1} << 1) | (uint64_t{1} << 2);
    const int col = sector.index_of(state_initial);
    const int row = sector.index_of(state_final);
    assert(col >= 0);
    assert(row >= 0);

    const OpResult forward = apply_two_body(state_initial, a, b, c, d);
    assert(forward.valid);
    assert(forward.state == state_final);
    assert(close_complex(dense_get(dense, n, row, col), amplitude * static_cast<double>(forward.sign)));
    assert(close_complex(dense_get(dense, n, col, row), std::conj(dense_get(dense, n, row, col))));
    compare_matrix_free(sector, {}, terms, dense);
}

void test_input_validation() {
    const FullBasis basis(2, 2, 1);
    const MomentumSector sector(basis, 0, 0);

    try {
        SectorHamiltonianBuilder bad(sector, 0);
        (void)bad;
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    const SectorHamiltonianBuilder builder(sector, 4);

    try {
        (void)builder.build_sparse({{4, 0, {1.0, 0.0}}}, {});
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    try {
        (void)builder.build_sparse({}, {{0, 1, 2, -1, {1.0, 0.0}}});
        assert(false);
    } catch (const std::invalid_argument&) {
    }
}

}  // namespace

int main() {
    test_diagonal_number_operator();
    test_one_body_hopping();
    test_density_density();
    test_two_body_scattering_and_hermiticity();
    test_input_validation();
    return 0;
}
