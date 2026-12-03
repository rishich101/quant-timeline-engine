// Fast C++17 EWMA covariance and marginal risk contribution kernel.
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using Matrix = std::vector<std::vector<double>>;

Matrix ewma_covariance(const Matrix& returns, double lambda = 0.94) {
    const size_t T = returns.size();
    const size_t N = returns[0].size();
    Matrix cov(N, std::vector<double>(N, 0.0));

    double weight_sum = 0.0;
    for (size_t t = 0; t < T; ++t) {
        double w = std::pow(lambda, static_cast<double>(T - 1 - t));
        weight_sum += w;
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < N; ++j) {
                cov[i][j] += w * returns[t][i] * returns[t][j];
            }
        }
    }
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            cov[i][j] /= weight_sum;
        }
    }
    return cov;
}

std::vector<double> marginal_risk_contribution(const Matrix& cov,
                                               const std::vector<double>& w) {
    const size_t N = w.size();
    std::vector<double> sigma_w(N, 0.0);
    double port_var = 0.0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            sigma_w[i] += cov[i][j] * w[j];
        }
        port_var += w[i] * sigma_w[i];
    }
    double port_vol = std::sqrt(port_var);
    std::vector<double> mrc(N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        mrc[i] = (port_vol > 1e-12) ? (w[i] * sigma_w[i] / port_vol) : 0.0;
    }
    return mrc;
}

int main() {
    Matrix sample_returns = {
        { 0.012,  0.008,  0.018},
        {-0.006, -0.004, -0.011},
        { 0.009,  0.007,  0.014},
        { 0.003,  0.005,  0.002},
        {-0.008, -0.005, -0.012}
    };
    std::vector<double> weights = {0.40, 0.35, 0.25};
    Matrix cov = ewma_covariance(sample_returns, 0.94);
    auto mrc = marginal_risk_contribution(cov, weights);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "EWMA Marginal Risk Contributions:\n";
    for (size_t i = 0; i < mrc.size(); ++i) {
        std::cout << "  Asset " << i << ": " << mrc[i] << "\n";
    }
    return 0;
}
