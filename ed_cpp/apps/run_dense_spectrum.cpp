#include "DenseSpectrumRunner.hpp"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

struct Args {
    int N1 = -1;
    int N2 = -1;
    int Ne = -1;
    std::string one_body;
    std::string two_body;
    std::string output;
    int num_eigs_per_sector = 10;
    int max_sector_dim = 5000;
};

int parse_int_arg(const std::string& value, const std::string& name) {
    try {
        return std::stoi(value);
    } catch (const std::exception&) {
        throw std::invalid_argument("invalid integer for " + name + ": " + value);
    }
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 >= argc) {
            throw std::invalid_argument("missing value for " + key);
        }
        const std::string value = argv[++i];
        if (key == "--N1") {
            args.N1 = parse_int_arg(value, key);
        } else if (key == "--N2") {
            args.N2 = parse_int_arg(value, key);
        } else if (key == "--Ne") {
            args.Ne = parse_int_arg(value, key);
        } else if (key == "--one-body") {
            args.one_body = value;
        } else if (key == "--two-body") {
            args.two_body = value;
        } else if (key == "--output") {
            args.output = value;
        } else if (key == "--num-eigs-per-sector") {
            args.num_eigs_per_sector = parse_int_arg(value, key);
        } else if (key == "--max-sector-dim") {
            args.max_sector_dim = parse_int_arg(value, key);
        } else {
            throw std::invalid_argument("unknown argument: " + key);
        }
    }
    if (args.N1 <= 0 || args.N2 <= 0 || args.Ne < 0 || args.one_body.empty() || args.two_body.empty() || args.output.empty()) {
        throw std::invalid_argument("required args: --N1 --N2 --Ne --one-body --two-body --output");
    }
    return args;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Args args = parse_args(argc, argv);
        const auto levels = run_dense_spectrum(
            args.N1,
            args.N2,
            args.Ne,
            args.one_body,
            args.two_body,
            args.num_eigs_per_sector,
            args.max_sector_dim
        );
        const auto summary = summarize_spectrum(args.N1, args.N2, args.Ne, levels);
        write_spectrum_csv(args.output, levels);
        write_spectrum_summary(summary_path_for_csv(args.output), summary);
        std::cout << "wrote " << args.output << "\n";
        std::cout << "max_hermiticity_error=" << summary.max_hermiticity_error << "\n";
    } catch (const std::exception& err) {
        std::cerr << "run_dense_spectrum: " << err.what() << "\n";
        return 1;
    }
    return 0;
}
