#pragma once

#include <string>
#include <vector>

struct SpectrumLevel {
    int N1;
    int N2;
    int Ne;
    int Norb;
    int K1;
    int K2;
    int sector_dim;
    int level_index;
    double energy;
    double hermiticity_error;
    bool skipped;
};

struct GapDiagnostic {
    double ground_manifold_width;
    double gap_after_three;
    double gap_ratio;
};

struct DenseSpectrumSummary {
    int N1;
    int N2;
    int Ne;
    int Norb;
    size_t total_hilbert_dim;
    int num_sectors;
    size_t max_sector_dim;
    double max_hermiticity_error;
    std::vector<SpectrumLevel> sorted_levels;
    GapDiagnostic gap;
};

std::vector<SpectrumLevel> run_dense_spectrum(
    int N1,
    int N2,
    int Ne,
    const std::string& one_body_path,
    const std::string& two_body_path,
    int num_eigs_per_sector,
    int max_sector_dim
);

DenseSpectrumSummary summarize_spectrum(int N1, int N2, int Ne, const std::vector<SpectrumLevel>& levels);

GapDiagnostic three_state_gap_diagnostic(const std::vector<SpectrumLevel>& sorted_levels, double tiny = 1e-14);

void write_spectrum_csv(const std::string& path, const std::vector<SpectrumLevel>& levels);

void write_spectrum_summary(const std::string& path, const DenseSpectrumSummary& summary);

std::string summary_path_for_csv(const std::string& csv_path);
