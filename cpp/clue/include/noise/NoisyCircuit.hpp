#ifndef CLUE_NOISE_NOISY_CIRCUIT_H
#define CLUE_NOISE_NOISY_CIRCUIT_H

#include <array>
#include <cstddef>
#include <random>
#include <vector>

#include "QuantumComputation.hpp"
#include "dd/Package.hpp"
#include "noise/Basis.hpp"

namespace noise
{
    typedef std::mt19937_64 Rng;

    struct PauliError
    {
        std::size_t gate;
        qc::Qubit qubit;
        char pauli;

        bool operator==(const PauliError &other) const
        {
            return gate == other.gate && qubit == other.qubit && pauli == other.pauli;
        }
    };

    class NoisyCircuit
    {
    private:
        dd::Package<> *package;
        qc::QuantumComputation circuit;
        std::vector<double> lambdas;                     // depolarising parameter of every gate
        std::vector<std::vector<qc::Qubit>> gate_qubits; // the qubits every gate acts on
        std::vector<dd::mEdge> gate_dds;                 // one matrix DD per gate, built once
        std::vector<std::array<dd::mEdge, 3>> pauli_dds; // X, Y, Z on every qubit, built once

    public:
        NoisyCircuit(const qc::QuantumComputation &circuit, double epsilon, dd::Package<> &package, const ErrorRates &rates = IBM_BOSTON);
        ~NoisyCircuit();
        NoisyCircuit(const NoisyCircuit &) = delete;
        NoisyCircuit &operator=(const NoisyCircuit &) = delete;

        std::size_t qubits() const { return this->circuit.getNqubits(); }
        std::size_t gate_count() const { return this->lambdas.size(); }
        /* The depolarising parameter of gate number `gate`. */
        double lambda(std::size_t gate) const { return this->lambdas.at(gate); }
        /* The probability that a run has no error at all. */
        double clean_run_probability() const;

        std::vector<PauliError> sample_errors(Rng &rng) const;

        qc::QuantumComputation trajectory(const std::vector<PauliError> &errors) const;

        dd::vEdge apply(const dd::vEdge &state, const std::vector<PauliError> &errors) const;

        /* One stochastic run: `apply(state, sample_errors(rng))`. */
        dd::vEdge run(const dd::vEdge &state, Rng &rng) const;
    };
}

#endif
