#include "DispersionInput.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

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

double parse_double(const std::string& field, const std::string& label) {
    try {
        size_t pos = 0;
        const double value = std::stod(field, &pos);
        if (pos != field.size() || !std::isfinite(value)) {
            throw std::runtime_error("invalid floating-point value");
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error("failed to parse finite floating field " + label + ": " + field);
    }
}

int parse_metadata_int(const std::string& line, const std::string& key) {
    const std::string prefix = "# " + key + "=";
    const std::string compact_prefix = "#" + key + "=";
    if (line.rfind(prefix, 0) == 0) {
        return parse_int(trim(line.substr(prefix.size())), key);
    }
    if (line.rfind(compact_prefix, 0) == 0) {
        return parse_int(trim(line.substr(compact_prefix.size())), key);
    }
    return -1;
}

}  // namespace

DispersionInput DispersionInput::read_csv(const std::string& path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open dispersion CSV: " + path);
    }

    int metadata_N1 = -1;
    int metadata_N2 = -1;
    bool saw_header = false;
    std::vector<DispersionPoint> points;

    std::string line;
    while (std::getline(input, line)) {
        const std::string stripped = trim(line);
        if (stripped.empty()) {
            continue;
        }
        if (stripped[0] == '#') {
            const int n1 = parse_metadata_int(stripped, "N1");
            const int n2 = parse_metadata_int(stripped, "N2");
            if (n1 > 0) {
                metadata_N1 = n1;
            }
            if (n2 > 0) {
                metadata_N2 = n2;
            }
            continue;
        }

        if (!saw_header) {
            const auto header = split_csv_line(stripped);
            const std::vector<std::string> expected = {"index", "k1", "k2", "kx", "ky", "energy"};
            if (header != expected) {
                throw std::runtime_error("dispersion CSV has unexpected header");
            }
            saw_header = true;
            continue;
        }

        const auto fields = split_csv_line(stripped);
        if (fields.size() != 6) {
            throw std::runtime_error("dispersion CSV row does not have 6 fields");
        }
        points.push_back(
            {
                parse_int(fields[0], "index"),
                parse_int(fields[1], "k1"),
                parse_int(fields[2], "k2"),
                parse_double(fields[3], "kx"),
                parse_double(fields[4], "ky"),
                parse_double(fields[5], "energy"),
            }
        );
    }

    if (!saw_header || points.empty()) {
        throw std::runtime_error("dispersion CSV is missing header or rows");
    }

    int N1 = metadata_N1;
    int N2 = metadata_N2;
    if (N1 <= 0) {
        int max_k1 = -1;
        for (const auto& point : points) {
            max_k1 = std::max(max_k1, point.k1);
        }
        N1 = max_k1 + 1;
    }
    if (N2 <= 0) {
        int max_k2 = -1;
        for (const auto& point : points) {
            max_k2 = std::max(max_k2, point.k2);
        }
        N2 = max_k2 + 1;
    }
    if (N1 <= 0 || N2 <= 0) {
        throw std::runtime_error("failed to infer positive N1,N2 from dispersion CSV");
    }

    const int Norb = N1 * N2;
    if (static_cast<int>(points.size()) != Norb) {
        throw std::runtime_error("dispersion CSV row count does not match N1*N2");
    }

    std::vector<bool> seen(static_cast<size_t>(Norb), false);
    for (const auto& point : points) {
        if (point.k1 < 0 || point.k1 >= N1 || point.k2 < 0 || point.k2 >= N2) {
            throw std::runtime_error("dispersion CSV momentum index is out of range");
        }
        const int expected_index = point.k1 + N1 * point.k2;
        if (point.index != expected_index) {
            throw std::runtime_error("dispersion CSV index does not match k1 + N1*k2");
        }
        if (point.index < 0 || point.index >= Norb) {
            throw std::runtime_error("dispersion CSV index is out of range");
        }
        if (seen[static_cast<size_t>(point.index)]) {
            throw std::runtime_error("dispersion CSV contains duplicate index");
        }
        seen[static_cast<size_t>(point.index)] = true;
    }
    for (bool found : seen) {
        if (!found) {
            throw std::runtime_error("dispersion CSV indices are not contiguous");
        }
    }

    std::sort(points.begin(), points.end(), [](const DispersionPoint& lhs, const DispersionPoint& rhs) {
        return lhs.index < rhs.index;
    });
    return DispersionInput(N1, N2, points);
}

int DispersionInput::N1() const {
    return N1_;
}

int DispersionInput::N2() const {
    return N2_;
}

int DispersionInput::Norb() const {
    return N1_ * N2_;
}

const std::vector<DispersionPoint>& DispersionInput::points() const {
    return points_;
}

std::vector<double> DispersionInput::energies() const {
    std::vector<double> result(static_cast<size_t>(Norb()));
    for (const auto& point : points_) {
        result[static_cast<size_t>(point.index)] = point.energy;
    }
    return result;
}

DispersionInput::DispersionInput(int N1, int N2, std::vector<DispersionPoint> points)
    : N1_(N1), N2_(N2), points_(std::move(points)) {}
