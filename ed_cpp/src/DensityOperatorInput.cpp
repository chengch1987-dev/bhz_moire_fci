#include "DensityOperatorInput.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

std::string trim(const std::string& input) {
    const auto first = input.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        return "";
    }
    const auto last = input.find_last_not_of(" \t\r\n");
    return input.substr(first, last - first + 1);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(trim(field));
    }
    return fields;
}

int parse_int(const std::string& field, const std::string& label) {
    try {
        size_t pos = 0;
        const int value = std::stoi(field, &pos);
        if (pos != field.size()) {
            throw std::runtime_error("trailing characters");
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error("failed to parse integer field " + label + ": " + field);
    }
}

double parse_finite_double(const std::string& field, const std::string& label) {
    try {
        size_t pos = 0;
        const double value = std::stod(field, &pos);
        if (pos != field.size() || !std::isfinite(value)) {
            throw std::runtime_error("non-finite or trailing characters");
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error("failed to parse finite floating field " + label + ": " + field);
    }
}

void validate_Norb(int Norb) {
    if (Norb < 1 || Norb > 64) {
        throw std::invalid_argument("DensityOperatorInput requires 1 <= Norb <= 64");
    }
}

void validate_orbital(int orbital, int Norb) {
    if (orbital < 0 || orbital >= Norb) {
        throw std::runtime_error("density operator orbital index is out of range");
    }
}

}  // namespace

DensityOperatorInput DensityOperatorInput::read_csv(const std::string& path, int Norb) {
    validate_Norb(Norb);
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open density operator CSV: " + path);
    }

    bool saw_header = false;
    DensityOperatorInput result;
    std::string line;
    while (std::getline(input, line)) {
        const std::string stripped = trim(line);
        if (stripped.empty() || stripped[0] == '#') {
            continue;
        }
        if (!saw_header) {
            if (split_csv_line(stripped) != std::vector<std::string>{"q1", "q2", "a", "b", "re", "im"}) {
                throw std::runtime_error("density operator CSV has unexpected header");
            }
            saw_header = true;
            continue;
        }

        const auto fields = split_csv_line(stripped);
        if (fields.size() != 6) {
            throw std::runtime_error("density operator CSV row does not have 6 fields");
        }
        const int q1 = parse_int(fields[0], "q1");
        const int q2 = parse_int(fields[1], "q2");
        const int a = parse_int(fields[2], "a");
        const int b = parse_int(fields[3], "b");
        validate_orbital(a, Norb);
        validate_orbital(b, Norb);
        result.terms_.push_back({q1, q2, a, b, {parse_finite_double(fields[4], "re"), parse_finite_double(fields[5], "im")}});
    }

    if (!saw_header) {
        throw std::runtime_error("density operator CSV is missing header");
    }
    return result;
}

std::vector<std::pair<int, int>> DensityOperatorInput::q_vectors() const {
    std::set<std::pair<int, int>> unique;
    for (const auto& term : terms_) {
        unique.emplace(term.q1, term.q2);
    }
    return {unique.begin(), unique.end()};
}

std::vector<OneBodyTerm> DensityOperatorInput::terms_for_q(int q1, int q2) const {
    std::vector<OneBodyTerm> terms;
    for (const auto& term : terms_) {
        if (term.q1 == q1 && term.q2 == q2) {
            terms.push_back({term.a, term.b, term.amplitude});
        }
    }
    return terms;
}
