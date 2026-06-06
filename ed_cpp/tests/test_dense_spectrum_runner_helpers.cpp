#include "DenseSpectrumRunner.hpp"

#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::string repo_path(const std::string& relative) {
    return std::string(ED_CPP_REPO_ROOT) + "/" + relative;
}

void test_gap_diagnostic() {
    std::vector<SpectrumLevel> levels = {
        {1, 1, 1, 1, 0, 0, 1, 0, 1.0, 0.0, false, "dense", 1, 0},
        {1, 1, 1, 1, 0, 0, 1, 1, 1.1, 0.0, false, "dense", 1, 0},
        {1, 1, 1, 1, 0, 0, 1, 2, 1.4, 0.0, false, "dense", 1, 0},
        {1, 1, 1, 1, 0, 0, 1, 3, 2.0, 0.0, false, "dense", 1, 0},
    };
    const auto gap = three_state_gap_diagnostic(levels);
    assert(std::abs(gap.ground_manifold_width - 0.4) < 1e-12);
    assert(std::abs(gap.gap_after_three - 0.6) < 1e-12);
    assert(std::abs(gap.gap_ratio - 1.5) < 1e-12);
}

void test_summary_sorting_and_csv_writer() {
    std::vector<SpectrumLevel> levels = {
        {2, 2, 1, 4, 1, 0, 2, 0, 3.0, 1e-14, false, "dense", 1, 0},
        {2, 2, 1, 4, 0, 0, 2, 0, 1.0, 2e-14, false, "dense", 1, 0},
        {2, 2, 1, 4, 0, 1, 2, 0, 2.0, 3e-14, false, "dense", 1, 0},
    };
    const auto summary = summarize_spectrum(2, 2, 1, levels);
    assert(summary.sorted_levels[0].energy == 1.0);
    assert(summary.sorted_levels[1].energy == 2.0);
    assert(summary.max_hermiticity_error == 3e-14);

    const auto csv_path = std::filesystem::temp_directory_path() / "dense_spectrum_runner_test.csv";
    write_spectrum_csv(csv_path.string(), levels);
    write_spectrum_summary(summary_path_for_csv(csv_path.string()), summary);
    assert(std::filesystem::exists(csv_path));
    assert(std::filesystem::exists(summary_path_for_csv(csv_path.string())));
}

void test_imported_projected_runner_tiny() {
    const std::string prefix = repo_path("data/ed_inputs/qwz_projected_m-1p3_aM8_V0p85_b83_N1xN2_3x4");
    const auto levels = run_dense_spectrum(
        3,
        4,
        4,
        prefix + "_one_body.csv",
        prefix + "_two_body.csv",
        2,
        5000
    );
    assert(!levels.empty());
    for (const auto& level : levels) {
        assert(level.skipped || std::isfinite(level.energy));
        assert(level.hermiticity_error < 1e-9);
    }
}

}  // namespace

int main() {
    test_gap_diagnostic();
    test_summary_sorting_and_csv_writer();
    test_imported_projected_runner_tiny();
    return 0;
}
