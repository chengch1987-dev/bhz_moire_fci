#include "SpinfulDecoupledHamiltonian.hpp"

#include "SpinfulFermionOps.hpp"

#include <stdexcept>

namespace {

SpinfulOpResult apply_two_body_up(SpinfulState state, int a, int b, int c, int d) {
    const SpinfulOpResult first = annihilate_up(state, d);
    if (!first.valid) {
        return {false, state, 0};
    }
    const SpinfulOpResult second = annihilate_up(first.state, c);
    if (!second.valid) {
        return {false, state, 0};
    }
    const SpinfulOpResult third = create_up(second.state, b);
    if (!third.valid) {
        return {false, state, 0};
    }
    const SpinfulOpResult fourth = create_up(third.state, a);
    if (!fourth.valid) {
        return {false, state, 0};
    }
    return {true, fourth.state, first.sign * second.sign * third.sign * fourth.sign};
}

SpinfulOpResult apply_two_body_down(SpinfulState state, int a, int b, int c, int d) {
    const SpinfulOpResult first = annihilate_down(state, d);
    if (!first.valid) {
        return {false, state, 0};
    }
    const SpinfulOpResult second = annihilate_down(first.state, c);
    if (!second.valid) {
        return {false, state, 0};
    }
    const SpinfulOpResult third = create_down(second.state, b);
    if (!third.valid) {
        return {false, state, 0};
    }
    const SpinfulOpResult fourth = create_down(third.state, a);
    if (!fourth.valid) {
        return {false, state, 0};
    }
    return {true, fourth.state, first.sign * second.sign * third.sign * fourth.sign};
}

}  // namespace

SpinfulDecoupledHamiltonian::SpinfulDecoupledHamiltonian(
    const SpinfulMomentumSector& sector,
    int Norb
) : sector_(sector), Norb_(Norb) {
    if (Norb_ < 1 || Norb_ > 64) {
        throw std::invalid_argument("SpinfulDecoupledHamiltonian requires 1 <= Norb <= 64");
    }
}

SparseMatrixBuilder SpinfulDecoupledHamiltonian::build_sparse(
    const std::vector<OneBodyTerm>& one_body_terms,
    const std::vector<TwoBodyTerm>& two_body_terms,
    double drop_tolerance
) const {
    validate_terms(one_body_terms, two_body_terms);

    SparseMatrixBuilder matrix(static_cast<int>(sector_.size()), static_cast<int>(sector_.size()));

    for (size_t col = 0; col < sector_.states().size(); ++col) {
        const SpinfulState state = sector_.states()[col];

        for (const auto& term : one_body_terms) {
            const SpinfulOpResult up_result = apply_cdagger_c_up(state, term.a, term.b);
            if (up_result.valid) {
                const int row = sector_.index_of(up_result.state);
                if (row >= 0) {
                    matrix.add(
                        row,
                        static_cast<int>(col),
                        term.amplitude * static_cast<double>(up_result.sign)
                    );
                }
            }

            const SpinfulOpResult down_result = apply_cdagger_c_down(state, term.a, term.b);
            if (down_result.valid) {
                const int row = sector_.index_of(down_result.state);
                if (row >= 0) {
                    matrix.add(
                        row,
                        static_cast<int>(col),
                        term.amplitude * static_cast<double>(down_result.sign)
                    );
                }
            }
        }

        for (const auto& term : two_body_terms) {
            const SpinfulOpResult up_result = apply_two_body_up(state, term.a, term.b, term.c, term.d);
            if (up_result.valid) {
                const int row = sector_.index_of(up_result.state);
                if (row >= 0) {
                    matrix.add(
                        row,
                        static_cast<int>(col),
                        term.amplitude * static_cast<double>(up_result.sign)
                    );
                }
            }

            const SpinfulOpResult down_result = apply_two_body_down(state, term.a, term.b, term.c, term.d);
            if (down_result.valid) {
                const int row = sector_.index_of(down_result.state);
                if (row >= 0) {
                    matrix.add(
                        row,
                        static_cast<int>(col),
                        term.amplitude * static_cast<double>(down_result.sign)
                    );
                }
            }
        }
    }

    matrix.finalize(drop_tolerance);
    return matrix;
}

void SpinfulDecoupledHamiltonian::validate_orbital(int orbital) const {
    if (orbital < 0 || orbital >= Norb_) {
        throw std::invalid_argument("spinful decoupled Hamiltonian term orbital index is out of range");
    }
}

void SpinfulDecoupledHamiltonian::validate_terms(
    const std::vector<OneBodyTerm>& one_body_terms,
    const std::vector<TwoBodyTerm>& two_body_terms
) const {
    for (const auto& term : one_body_terms) {
        validate_orbital(term.a);
        validate_orbital(term.b);
    }
    for (const auto& term : two_body_terms) {
        validate_orbital(term.a);
        validate_orbital(term.b);
        validate_orbital(term.c);
        validate_orbital(term.d);
    }
}
