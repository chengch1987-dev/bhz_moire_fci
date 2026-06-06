#pragma once

#include <complex>
#include <string>
#include <vector>

struct OrbitalLinkTerm {
    int i;
    int j;
    int dir;
    int source_orb;
    int target_orb;
    std::complex<double> overlap;
    bool is_boundary;
};

class TwistOrbitalOverlapInput {
public:
    static TwistOrbitalOverlapInput read_csv(const std::string& path, int Ntheta, int Norb);

    std::vector<OrbitalLinkTerm> terms_for_link(int i, int j, int dir) const;

private:
    int Ntheta_ = 0;
    int Norb_ = 0;
    std::vector<std::vector<OrbitalLinkTerm>> links_;

    size_t link_index(int i, int j, int dir) const;
    void validate_link(int i, int j, int dir) const;
};
