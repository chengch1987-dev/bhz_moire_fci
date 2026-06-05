#include "Basis.hpp"
#include "DenseDiagonalization.hpp"
#include "HamiltonianTermInput.hpp"
#include "MomentumSector.hpp"
#include "SectorHamiltonianBuilder.hpp"

#include <cassert>
#include <complex>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Complex = std::complex<double>;

std::string data_path(const std::string& name) {
    return std::string(ED_CPP_TEST_DATA_DIR) + "/" + name;
}

bool close_complex(Complex lhs, Complex rhs, double tol = 1e-12) {
    return std::abs(lhs - rhs) <= tol;
}

void write_file(const std::filesystem::path& path, const std::string& contents) {
    std::ofstream output(path);
    output << contents;
}

std::vector<Complex> dense_from_terms(
    const MomentumSector& sector,
    int Norb,
    const std::vector<OneBodyTerm>& one_body,
    const std::vector<TwoBodyTerm>& two_body
) {
    const SectorHamiltonianBuilder builder(sector, Norb);
    return builder.build_sparse(one_body, two_body).to_dense_row_major();
}

void assert_same_dense(const std::vector<Complex>& lhs, const std::vector<Complex>& rhs) {
    assert(lhs.size() == rhs.size());
    for (size_t i = 0; i < lhs.size(); ++i) {
        assert(close_complex(lhs[i], rhs[i]));
    }
}

void test_one_body_reader() {
    const auto terms = HamiltonianTermInput::read_one_body_csv(data_path("artificial_one_body.csv"), 4);
    assert(terms.size() == 4);

    assert(terms[0].a == 0);
    assert(terms[0].b == 0);
    assert(close_complex(terms[0].amplitude, {1.25, 0.0}));

    assert(terms[1].a == 1);
    assert(terms[1].b == 1);
    assert(close_complex(terms[1].amplitude, {-0.5, 0.0}));

    assert(terms[2].a == 2);
    assert(terms[2].b == 3);
    assert(close_complex(terms[2].amplitude, {0.75, -0.25}));

    assert(terms[3].a == 3);
    assert(terms[3].b == 2);
    assert(close_complex(terms[3].amplitude, {0.75, 0.25}));
}

void test_two_body_reader() {
    const auto terms = HamiltonianTermInput::read_two_body_csv(data_path("artificial_two_body.csv"), 4);
    assert(terms.size() == 3);

    assert(terms[0].a == 0);
    assert(terms[0].b == 1);
    assert(terms[0].c == 1);
    assert(terms[0].d == 0);
    assert(close_complex(terms[0].amplitude, {0.5, 0.0}));

    assert(terms[1].a == 1);
    assert(terms[1].b == 2);
    assert(terms[1].c == 3);
    assert(terms[1].d == 0);
    assert(close_complex(terms[1].amplitude, {0.25, -0.75}));

    assert(terms[2].a == 0);
    assert(terms[2].b == 3);
    assert(terms[2].c == 2);
    assert(terms[2].d == 1);
    assert(close_complex(terms[2].amplitude, {0.25, 0.75}));
}

void expect_runtime_error_for_file(const std::string& contents, bool two_body) {
    const auto path = std::filesystem::temp_directory_path() / "bad_hamiltonian_term_input.csv";
    write_file(path, contents);
    try {
        if (two_body) {
            (void)HamiltonianTermInput::read_two_body_csv(path.string(), 4);
        } else {
            (void)HamiltonianTermInput::read_one_body_csv(path.string(), 4);
        }
        assert(false);
    } catch (const std::runtime_error&) {
    }
}

void test_malformed_files() {
    try {
        (void)HamiltonianTermInput::read_one_body_csv(data_path("artificial_one_body.csv"), 0);
        assert(false);
    } catch (const std::invalid_argument&) {
    }

    expect_runtime_error_for_file("# only comments\n", false);
    expect_runtime_error_for_file("a,b,re,im\n0,1,2\n", false);
    expect_runtime_error_for_file("a,b,re,im\n4,1,1,0\n", false);
    expect_runtime_error_for_file("a,b,re,im\n0,1,nan,0\n", false);
    expect_runtime_error_for_file("a,b,c,d,re,im\n0,1,2,3,inf,0\n", true);
    expect_runtime_error_for_file("a,b,c,d,re,im\n0,1,2,3,1\n", true);
    expect_runtime_error_for_file("a,b,c,d,re,im\n0,1,2,4,1,0\n", true);
}

void test_matrix_consistency_with_manual_terms() {
    const int Norb = 4;
    const FullBasis basis(4, 1, 2);
    const MomentumSector sector(basis, 3, 0);

    const auto csv_one_body = HamiltonianTermInput::read_one_body_csv(data_path("artificial_one_body.csv"), Norb);
    const auto csv_two_body = HamiltonianTermInput::read_two_body_csv(data_path("artificial_two_body.csv"), Norb);
    const std::vector<OneBodyTerm> manual_one_body = {
        {0, 0, {1.25, 0.0}},
        {1, 1, {-0.5, 0.0}},
        {2, 3, {0.75, -0.25}},
        {3, 2, {0.75, 0.25}},
    };
    const std::vector<TwoBodyTerm> manual_two_body = {
        {0, 1, 1, 0, {0.5, 0.0}},
        {1, 2, 3, 0, {0.25, -0.75}},
        {0, 3, 2, 1, {0.25, 0.75}},
    };

    const auto dense_csv = dense_from_terms(sector, Norb, csv_one_body, csv_two_body);
    const auto dense_manual = dense_from_terms(sector, Norb, manual_one_body, manual_two_body);
    assert_same_dense(dense_csv, dense_manual);
}

void test_combined_reader_and_hermitian_file() {
    const int Norb = 4;
    const auto input =
        HamiltonianTermInput::read(data_path("artificial_one_body.csv"), data_path("artificial_two_body.csv"), Norb);

    const FullBasis basis(4, 1, 2);
    const MomentumSector sector(basis, 3, 0);
    const SectorHamiltonianBuilder builder(sector, Norb);
    const auto sparse = builder.build_sparse(input.one_body_terms, input.two_body_terms);
    const Eigen::MatrixXcd H = to_eigen_dense_hermitian(sparse);
    assert(max_hermiticity_error(H) < 1e-12);

    const auto result = diagonalize_dense_hermitian(sparse);
    assert(result.eigenvalues.size() == sector.size());
    for (size_t i = 1; i < result.eigenvalues.size(); ++i) {
        assert(result.eigenvalues[i - 1] <= result.eigenvalues[i] + 1e-12);
    }
}

}  // namespace

int main() {
    test_one_body_reader();
    test_two_body_reader();
    test_malformed_files();
    test_matrix_consistency_with_manual_terms();
    test_combined_reader_and_hermitian_file();
    return 0;
}
