#include "noise/NQB.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace noise
{
    ScalarProductNQB::ScalarProductNQB(const std::vector<std::vector<double>> &gram, double delta) : threshold(delta)
    {
        const std::size_t powers = gram.size();
        if (powers == 0)
            throw std::invalid_argument("The Gram matrix is empty");
        for (const auto &row : gram)
            if (row.size() != powers)
                throw std::invalid_argument("The Gram matrix is not square");
        if (delta < 0)
            throw std::invalid_argument("delta must be non-negative");

        this->gammas.assign(powers, std::vector<double>());
        for (std::size_t k = 1; k <= powers; k++)
        {
            double residual = gram[k - 1][k - 1];
            for (std::size_t i = 1; i < k; i++)
                residual -= this->gammas[k - 1][i - 1] * this->gammas[k - 1][i - 1];
            this->residual_norms.push_back(residual);

            if (!(residual > delta * delta))
            {
                this->is_closed = true;
                break;
            }

            const double eta = std::sqrt(residual);
            for (std::size_t l = k - 1; l < powers; l++)
            {
                double value = gram[l][k - 1];
                for (std::size_t i = 1; i < k; i++)
                    value -= this->gammas[k - 1][i - 1] * this->gammas[l][i - 1];
                this->gammas[l].push_back(value / eta);
            }
            this->dim = k;
        }
    }

    double ScalarProductNQB::gamma(std::size_t l, std::size_t k) const
    {
        if (l >= this->gammas.size() || k == 0 || k > this->dim)
            throw std::out_of_range("gamma_{" + std::to_string(l) + "," + std::to_string(k) + "} is not available");
        return k <= this->gammas[l].size() ? this->gammas[l][k - 1] : 0.0;
    }

    double ScalarProductNQB::eta(std::size_t k) const
    {
        return this->gamma(k - 1, k);
    }

    std::vector<std::vector<double>> ScalarProductNQB::reduced_matrix() const
    {
        if (!this->is_closed)
            throw std::logic_error("No power in the span of the lower ones was found: the reduced matrix needs more powers or a larger delta");

        const std::size_t d = this->dim;
        std::vector<std::vector<double>> C(d, std::vector<double>(d, 0.0));
        for (std::size_t r = 0; r < d; r++)
            for (std::size_t j = 0; j < d; j++)
            {
                double value = this->gamma(j + 1, r + 1);
                for (std::size_t i = 0; i < j; i++)
                    value -= C[r][i] * this->gamma(j, i + 1);
                C[r][j] = value / this->gamma(j, j + 1);
            }
        return C;
    }

    std::vector<double> ScalarProductNQB::coordinates(std::size_t power) const
    {
        const std::size_t d = this->dim;
        const std::size_t known = std::min(power, this->gammas.size() - 1);

        std::vector<double> c(d);
        for (std::size_t k = 1; k <= d; k++)
            c[k - 1] = this->gamma(known, k);
        if (known == power)
            return c;

        const auto C = this->reduced_matrix(); // throws unless closed
        for (std::size_t step = known; step < power; step++)
        {
            std::vector<double> next(d, 0.0);
            for (std::size_t i = 0; i < d; i++)
                for (std::size_t j = 0; j < d; j++)
                    next[i] += C[i][j] * c[j];
            c = next;
        }
        return c;
    }

    std::vector<double> ScalarProductNQB::basis_overlaps(const std::vector<double> &overlaps) const
    {
        if (overlaps.size() < this->dim)
            throw std::invalid_argument("Need <omega, A^l rho> for l = 0.." + std::to_string(this->dim - 1));

        std::vector<double> result(this->dim);
        for (std::size_t l = 1; l <= this->dim; l++)
        {
            double value = overlaps[l - 1];
            for (std::size_t k = 1; k < l; k++)
                value -= this->gamma(l - 1, k) * result[k - 1];
            result[l - 1] = value / this->eta(l);
        }
        return result;
    }

    double ScalarProductNQB::observable(const std::vector<double> &overlaps, std::size_t power) const
    {
        const auto c = this->coordinates(power);
        const auto w = this->basis_overlaps(overlaps);
        double result = 0.0;
        for (std::size_t i = 0; i < this->dim; i++)
            result += c[i] * w[i];
        return result;
    }
}
