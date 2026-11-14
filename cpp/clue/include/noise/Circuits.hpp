#ifndef CLUE_NOISE_CIRCUITS_H
#define CLUE_NOISE_CIRCUITS_H

#include <cstddef>
#include <cstdint>
#include <set>
#include <utility>
#include <vector>

#include "QuantumComputation.hpp"

namespace noise
{
    namespace grover
    {
        qc::QuantumComputation oracle_circuit(std::size_t n, std::size_t target);
        /* 2|s><s| - I = H^n X^n MCZ X^n H^n, up to a global sign. */
        qc::QuantumComputation diffuser_circuit(std::size_t n);
        qc::QuantumComputation prep_circuit(std::size_t n);
        qc::QuantumComputation iteration_circuit(std::size_t n, std::size_t target);
        std::size_t optimal_iterations(std::size_t n);
    }

    namespace maxcut
    {
        typedef std::vector<std::pair<qc::Qubit, qc::Qubit>> Edges;

        Edges random_graph(std::size_t n, double density, std::uint64_t seed);
        std::size_t cut_cost(std::size_t state, const Edges &edges);
        std::set<std::size_t> cut_values(std::size_t n, const Edges &edges);
        std::size_t cut_difference_count(std::size_t n, const Edges &edges);
        qc::QuantumComputation cost_circuit(std::size_t n, const Edges &edges, double gamma);
        /* State preparation, run once: the uniform superposition. */
        qc::QuantumComputation prep_circuit(std::size_t n);
    }
}

#endif
