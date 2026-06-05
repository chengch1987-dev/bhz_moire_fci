#include "HamiltonianTermInput.hpp"

#include <cmath>
#include <fstream>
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

void validate_Norb(int Norb) {
    if (Norb < 1 || Norb > 64) {
        throw std::invalid_argument("Hamiltonian term CSV reader requires 1 <= Norb <= 64");
    }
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

void validate_orbital(int orbital, int Norb) {
    if (orbital < 0 || orbital >= Norb) {
        throw std::runtime_error("Hamiltonian term orbital index is out of range");
    }
}

std::ifstream open_csv(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open Hamiltonian term CSV: " + path);
    }
    return input;
}

}  // namespace

std::vector<OneBodyTerm> HamiltonianTermInput::read_one_body_csv(const std::string& path, int Norb) {
    validate_Norb(Norb);
    auto input = open_csv(path);

    bool saw_header = false;
    std::vector<OneBodyTerm> terms;

    std::string line;
    while (std::getline(input, line)) {
        const std::string stripped = trim(line);
        if (stripped.empty() || stripped[0] == '#') {
            continue;
        }

        if (!saw_header) {
            if (split_csv_line(stripped) != std::vector<std::string>{"a", "b", "re", "im"}) {
                throw std::runtime_error("one-body CSV has unexpected header");
            }
            saw_header = true;
            continue;
        }

        const auto fields = split_csv_line(stripped);
        if (fields.size() != 4) {
            throw std::runtime_error("one-body CSV row does not have 4 fields");
        }
        const int a = parse_int(fields[0], "a");
        const int b = parse_int(fields[1], "b");
        validate_orbital(a, Norb);
        validate_orbital(b, Norb);
        terms.push_back({a, b, {parse_finite_double(fields[2], "re"), parse_finite_double(fields[3], "im")}});
    }

    if (!saw_header) {
        throw std::runtime_error("one-body CSV is missing header");
    }
    return terms;
}

std::vector<TwoBodyTerm> HamiltonianTermInput::read_two_body_csv(const std::string& path, int Norb) {
    validate_Norb(Norb);
    auto input = open_csv(path);

    bool saw_header = false;
    std::vector<TwoBodyTerm> terms;

    std::string line;
    while (std::getline(input, line)) {
        const std::string stripped = trim(line);
        if (stripped.empty() || stripped[0] == '#') {
            continue;
        }

        if (!saw_header) {
            if (split_csv_line(stripped) != std::vector<std::string>{"a", "b", "c", "d", "re", "im"}) {
                throw std::runtime_error("two-body CSV has unexpected header");
            }
            saw_header = true;
            continue;
        }

        const auto fields = split_csv_line(stripped);
        if (fields.size() != 6) {
            throw std::runtime_error("two-body CSV row does not have 6 fields");
        }
        const int a = parse_int(fields[0], "a");
        const int b = parse_int(fields[1], "b");
        const int c = parse_int(fields[2], "c");
        const int d = parse_int(fields[3], "d");
        validate_orbital(a, Norb);
        validate_orbital(b, Norb);
        validate_orbital(c, Norb);
        validate_orbital(d, Norb);
        terms.push_back(
            {a, b, c, d, {parse_finite_double(fields[4], "re"), parse_finite_double(fields[5], "im")}}
        );
    }

    if (!saw_header) {
        throw std::runtime_error("two-body CSV is missing header");
    }
    return terms;
}

HamiltonianTermInput HamiltonianTermInput::read(
    const std::string& one_body_path,
    const std::string& two_body_path,
    int Norb
) {
    return {
        read_one_body_csv(one_body_path, Norb),
        read_two_body_csv(two_body_path, Norb),
    };
}
