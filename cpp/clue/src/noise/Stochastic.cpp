#include "noise/Stochastic.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace noise
{
    std::size_t required_samples(std::size_t observations, double accuracy, double confidence)
    {
        if (observations == 0)
            throw std::invalid_argument("At least one observation is needed");
        if (!(accuracy > 0 && accuracy < 1))
            throw std::invalid_argument("The accuracy must lie in (0, 1), was given " + std::to_string(accuracy));
        if (!(confidence > 0 && confidence < 1))
            throw std::invalid_argument("The confidence must lie in (0, 1), was given " + std::to_string(confidence));
        return static_cast<std::size_t>(std::ceil(std::log(2.0 * static_cast<double>(observations) / confidence) / (2.0 * accuracy * accuracy)));
    }

    std::size_t gram_observations(std::size_t steps)
    {
        return (steps + 1) * (steps + 2) / 2;
    }

    StochasticSimulator::StochasticSimulator(const qc::QuantumComputation &preparation, const qc::QuantumComputation &iteration,
                                             double epsilon, std::uint64_t seed, const ErrorRates &rates)
        : rng(seed)
    {
        if (preparation.getNqubits() != iteration.getNqubits())
            throw std::invalid_argument("The preparation and the repeated unit act on registers of different sizes");

        const std::size_t n = iteration.getNqubits();
        this->dd_package = std::make_unique<dd::Package<>>(n);
        this->prep = std::make_unique<NoisyCircuit>(preparation, epsilon, *this->dd_package, rates);
        this->unit = std::make_unique<NoisyCircuit>(iteration, epsilon, *this->dd_package, rates);
        this->zero = this->dd_package->makeZeroState(n);
        this->dd_package->incRef(this->zero);
    }

    dd::vEdge StochasticSimulator::basis_state(std::size_t index)
    {
        const std::size_t n = this->qubits();
        if (index >= (1UL << n))
            throw std::invalid_argument("The basis state does not fit in the register");
        std::vector<bool> bits(n);
        for (std::size_t q = 0; q < n; q++)
            bits[q] = (index >> q) & 1UL;
        dd::vEdge state = this->dd_package->makeBasisState(n, bits);
        this->dd_package->incRef(state);
        return state;
    }

    std::vector<dd::vEdge> StochasticSimulator::run(std::size_t steps)
    {
        std::vector<dd::vEdge> states;
        states.reserve(steps + 1);
        states.push_back(this->prep->run(this->zero, this->rng));
        for (std::size_t step = 0; step < steps; step++)
            states.push_back(this->unit->run(states.back(), this->rng));
        return states;
    }

    void StochasticSimulator::release(std::vector<dd::vEdge> &states)
    {
        for (auto &state : states)
            this->dd_package->decRef(state);
        states.clear();
        this->dd_package->garbageCollect();
    }

    Estimate StochasticSimulator::estimate(std::size_t steps, std::size_t samples, const std::vector<dd::vEdge> &targets)
    {
        if (samples == 0)
            throw std::invalid_argument("At least one sample is needed");

        const std::size_t powers = steps + 1;
        Estimate result;
        result.samples = samples;
        result.gram.assign(powers, std::vector<double>(powers, 0.0));
        result.overlaps.assign(targets.size(), std::vector<double>(powers, 0.0));

        std::vector<std::vector<double>> pair(powers, std::vector<double>(powers, 0.0));
        for (std::size_t sample = 0; sample < samples; sample++)
        {
            auto v = this->run(steps);
            auto w = this->run(steps);

            for (std::size_t j = 0; j < powers; j++)
                for (std::size_t i = 0; i < powers; i++)
                    pair[j][i] = this->dd_package->fidelity(v[j], w[i]);

            for (std::size_t j = 0; j < powers; j++)
                for (std::size_t i = 0; i < powers; i++)
                    result.gram[j][i] += 0.5 * (pair[j][i] + pair[i][j]);

            for (std::size_t t = 0; t < targets.size(); t++)
                for (std::size_t l = 0; l < powers; l++)
                    result.overlaps[t][l] += 0.5 * (this->dd_package->fidelity(targets[t], v[l]) + this->dd_package->fidelity(targets[t], w[l]));

            this->release(v);
            this->release(w);
        }

        const double scale = 1.0 / static_cast<double>(samples);
        for (auto &row : result.gram)
            for (double &entry : row)
                entry *= scale;
        for (auto &row : result.overlaps)
            for (double &entry : row)
                entry *= scale;
        return result;
    }
}
