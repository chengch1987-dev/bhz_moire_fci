#pragma once

#include <string>
#include <vector>

struct DispersionPoint {
    int index;
    int k1;
    int k2;
    double kx;
    double ky;
    double energy;
};

class DispersionInput {
public:
    static DispersionInput read_csv(const std::string& path);

    int N1() const;
    int N2() const;
    int Norb() const;
    const std::vector<DispersionPoint>& points() const;
    std::vector<double> energies() const;

private:
    int N1_;
    int N2_;
    std::vector<DispersionPoint> points_;

    DispersionInput(int N1, int N2, std::vector<DispersionPoint> points);
};
