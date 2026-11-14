#ifndef CLUE_NOISE_STOCHASTIC_H
#define CLUE_NOISE_STOCHASTIC_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "QuantumComputation.hpp"
#include "dd/Package.hpp"
#include "noise/Basis.hpp"
#include "noise/NoisyCircuit.hpp"

namespace noise
{
    std::size_t required_samples(std::size_t observations, double accuracy, double confidence);

    std::size_t gram_observations(std::size_t steps);

    struct Estimate
    {
        std::size_t samples = 0;
        std::vector<std::vector<double>> gram;
        std::vector<std::vector<double>> overlaps;
    };

    class StochasticSimulator
    {
    private:
        std::unique_ptr<dd::Package<>> dd_package; // declared first: the circuits below hold DDs in it
        std::unique_ptr<NoisyCircuit> prep;
        std::unique_ptr<NoisyCircuit> unit;
        Rng rng;
        dd::vEdge zero;

    public:
        StochasticSimulator(const qc::QuantumComputation &preparation, const qc::QuantumComputation &iteration,
                            double epsilon, std::uint64_t seed, const ErrorRates &rates = IBM_BOSTON);

        std::size_t qubits() const { return this->unit->qubits(); }
        dd::Package<> &package() { return *this->dd_package; }
        const NoisyCircuit &preparation() const { return *this->prep; }
        const NoisyCircuit &iteration() const { return *this->unit; }

        dd::vEdge basis_state(std::size_t index);

        std::vector<dd::vEdge> run(std::size_t steps);
        void release(std::vector<dd::vEdge> &states);

        Estimate estimate(std::size_t steps, std::size_t samples, const std::vector<dd::vEdge> &targets = {});
    };
}

#endif
