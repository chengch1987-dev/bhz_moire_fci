#include "TwistOrbitalOverlapInput.hpp"

#include <cassert>
#include <filesystem>
#include <fstream>

int main() {
    const auto path = std::filesystem::temp_directory_path() / "twist_orbital_overlap_input_test.csv";
    std::ofstream out(path);
    out << "# model=test\n";
    out << "i,j,dir,source_orb,target_orb,re,im,is_boundary\n";
    for (int dir = 1; dir <= 2; ++dir) {
        for (int src = 0; src < 3; ++src) {
            out << "0,0," << dir << "," << src << "," << src << ",1,0,0\n";
        }
    }
    out.close();

    const auto input = TwistOrbitalOverlapInput::read_csv(path.string(), 1, 3);
    const auto terms = input.terms_for_link(0, 0, 1);
    assert(terms.size() == 3);
    assert(terms[2].source_orb == 2);
    assert(terms[2].target_orb == 2);
    assert(std::abs(terms[2].overlap.real() - 1.0) < 1e-12);
    return 0;
}
