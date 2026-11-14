#ifndef CLUE_NOISE_NQB_H
#define CLUE_NOISE_NQB_H

#include <cstddef>
#include <vector>

namespace noise
{
    class ScalarProductNQB
    {
    private:
        std::size_t dim = 0;
        bool is_closed = false;
        double threshold;
        std::vector<std::vector<double>> gammas; // gammas[l][k-1] = gamma_{l,k}
        std::vector<double> residual_norms;

    public:
        ScalarProductNQB(const std::vector<std::vector<double>> &gram, double delta);

        std::size_t dimension() const { return this->dim; }
        bool closed() const { return this->is_closed; }
        double delta() const { return this->threshold; }
        std::size_t powers() const { return this->gammas.size(); }

        double gamma(std::size_t l, std::size_t k) const;
        /* eta_k for 1 <= k <= dimension(). */
        double eta(std::size_t k) const;
        const std::vector<double> &residuals() const { return this->residual_norms; }

        std::vector<std::vector<double>> reduced_matrix() const;

        std::vector<double> coordinates(std::size_t power) const;

        std::vector<double> basis_overlaps(const std::vector<double> &overlaps) const;

        double observable(const std::vector<double> &overlaps, std::size_t power) const;
    };
}

#endif
