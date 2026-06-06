#include "TwistOrbitalOverlapInput.hpp"

#include "Orbital.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) {
        fields.push_back(field);
    }
    return fields;
}

int parse_int(const std::string& value, const std::string& name) {
    try {
        return std::stoi(value);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid integer for " + name + ": " + value);
    }
}

double parse_double(const std::string& value, const std::string& name) {
    try {
        return std::stod(value);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid floating-point value for " + name + ": " + value);
    }
}

}  // namespace

TwistOrbitalOverlapInput TwistOrbitalOverlapInput::read_csv(const std::string& path, int Ntheta, int Norb) {
    if (Ntheta <= 0 || Norb <= 0) {
        throw std::invalid_argument("TwistOrbitalOverlapInput requires positive Ntheta and Norb");
    }
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("could not open orbital-overlap CSV: " + path);
    }
    TwistOrbitalOverlapInput result;
    result.Ntheta_ = Ntheta;
    result.Norb_ = Norb;
    result.links_.resize(static_cast<size_t>(2 * Ntheta * Ntheta));

    std::string line;
    bool header_seen = false;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (!header_seen) {
            header_seen = true;
            continue;
        }
        const auto fields = split_csv_line(line);
        if (fields.size() != 8) {
            throw std::runtime_error("orbital-overlap CSV row must have 8 fields");
        }
        OrbitalLinkTerm term;
        term.i = parse_int(fields[0], "i");
        term.j = parse_int(fields[1], "j");
        term.dir = parse_int(fields[2], "dir");
        term.source_orb = parse_int(fields[3], "source_orb");
        term.target_orb = parse_int(fields[4], "target_orb");
        term.overlap = {parse_double(fields[5], "re"), parse_double(fields[6], "im")};
        term.is_boundary = parse_int(fields[7], "is_boundary") != 0;
        if (term.i < 0 || term.i >= Ntheta || term.j < 0 || term.j >= Ntheta || (term.dir != 1 && term.dir != 2)) {
            throw std::runtime_error("orbital-overlap row has invalid grid index or direction");
        }
        if (term.source_orb < 0 || term.source_orb >= Norb || term.target_orb < 0 || term.target_orb >= Norb) {
            throw std::runtime_error("orbital-overlap row has orbital index outside [0,Norb)");
        }
        if (!std::isfinite(term.overlap.real()) || !std::isfinite(term.overlap.imag())) {
            throw std::runtime_error("orbital-overlap row has non-finite amplitude");
        }
        result.links_[result.link_index(term.i, term.j, term.dir)].push_back(term);
    }
    if (!header_seen) {
        throw std::runtime_error("orbital-overlap CSV has no header");
    }
    for (int j = 0; j < Ntheta; ++j) {
        for (int i = 0; i < Ntheta; ++i) {
            result.validate_link(i, j, 1);
            result.validate_link(i, j, 2);
        }
    }
    return result;
}

std::vector<OrbitalLinkTerm> TwistOrbitalOverlapInput::terms_for_link(int i, int j, int dir) const {
    if (i < 0 || i >= Ntheta_ || j < 0 || j >= Ntheta_ || (dir != 1 && dir != 2)) {
        throw std::invalid_argument("requested orbital link is outside twist grid");
    }
    return links_[link_index(i, j, dir)];
}

size_t TwistOrbitalOverlapInput::link_index(int i, int j, int dir) const {
    return static_cast<size_t>((dir - 1) + 2 * (i + Ntheta_ * j));
}

void TwistOrbitalOverlapInput::validate_link(int i, int j, int dir) const {
    const auto& terms = links_[link_index(i, j, dir)];
    if (static_cast<int>(terms.size()) != Norb_) {
        throw std::runtime_error("orbital link does not contain exactly Norb terms");
    }
    std::vector<int> source_counts(static_cast<size_t>(Norb_), 0);
    std::vector<int> target_counts(static_cast<size_t>(Norb_), 0);
    for (const auto& term : terms) {
        ++source_counts[static_cast<size_t>(term.source_orb)];
        ++target_counts[static_cast<size_t>(term.target_orb)];
    }
    for (int orb = 0; orb < Norb_; ++orb) {
        if (source_counts[static_cast<size_t>(orb)] != 1 || target_counts[static_cast<size_t>(orb)] != 1) {
            throw std::runtime_error("orbital link is not a one-to-one source/target map");
        }
    }
}
