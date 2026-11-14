#include "noise/Circuits.hpp"

#include <algorithm>
#include <cmath>
#include <random>

#include "noise/Basis.hpp"

namespace noise
{
    namespace
    {
        std::vector<qc::Qubit> all_qubits(std::size_t n)
        {
            std::vector<qc::Qubit> qubits;
            for (std::size_t q = 0; q < n; q++)
                qubits.push_back(static_cast<qc::Qubit>(q));
            return qubits;
        }

        void append_oracle(qc::QuantumComputation &circuit, std::size_t n, std::size_t target)
        {
            std::vector<qc::Qubit> flips;
            for (std::size_t q = 0; q < n; q++)
                if (!((target >> q) & 1UL))
                    flips.push_back(static_cast<qc::Qubit>(q));

            for (qc::Qubit q : flips)
                x(circuit, q);
            mcz(circuit, all_qubits(n));
            for (qc::Qubit q : flips)
                x(circuit, q);
        }

        void append_diffuser(qc::QuantumComputation &circuit, std::size_t n)
        {
            const auto qubits = all_qubits(n);
            for (qc::Qubit q : qubits)
                h(circuit, q);
            for (qc::Qubit q : qubits)
                x(circuit, q);
            mcz(circuit, qubits);
            for (qc::Qubit q : qubits)
                x(circuit, q);
            for (qc::Qubit q : qubits)
                h(circuit, q);
        }
    }

    namespace grover
    {
        qc::QuantumComputation oracle_circuit(std::size_t n, std::size_t target)
        {
            if (target >= (1UL << n))
                throw std::invalid_argument("The Grover target does not fit in the register");
            qc::QuantumComputation circuit(n);
            append_oracle(circuit, n, target);
            return circuit;
        }

        qc::QuantumComputation diffuser_circuit(std::size_t n)
        {
            qc::QuantumComputation circuit(n);
            append_diffuser(circuit, n);
            return circuit;
        }

        qc::QuantumComputation prep_circuit(std::size_t n) { return hadamard_layer(n); }

        qc::QuantumComputation iteration_circuit(std::size_t n, std::size_t target)
        {
            if (target >= (1UL << n))
                throw std::invalid_argument("The Grover target does not fit in the register");
            qc::QuantumComputation circuit(n);
            append_oracle(circuit, n, target);
            append_diffuser(circuit, n);
            return circuit;
        }

        std::size_t optimal_iterations(std::size_t n)
        {
            const double pi = 3.14159265358979323846;
            const auto count = static_cast<std::size_t>(std::floor(pi / 4 * std::sqrt(std::pow(2.0, static_cast<double>(n)))));
            return std::max<std::size_t>(1, count);
        }
    }

    namespace maxcut
    {
        Edges random_graph(std::size_t n, double density, std::uint64_t seed)
        {
            std::mt19937_64 rng(seed);
            std::uniform_real_distribution<double> uniform(0.0, 1.0);
            Edges edges;
            for (std::size_t u = 0; u < n; u++)
                for (std::size_t v = u + 1; v < n; v++)
                    if (uniform(rng) < density)
                        edges.emplace_back(static_cast<qc::Qubit>(u), static_cast<qc::Qubit>(v));
            if (edges.empty() && n > 1)
                edges.emplace_back(0, 1);
            return edges;
        }

        std::size_t cut_cost(std::size_t state, const Edges &edges)
        {
            std::size_t cost = 0;
            for (const auto &edge : edges)
                if (((state >> edge.first) & 1UL) != ((state >> edge.second) & 1UL))
                    cost++;
            return cost;
        }

        std::set<std::size_t> cut_values(std::size_t n, const Edges &edges)
        {
            std::set<std::size_t> values;
            for (std::size_t state = 0; state < (1UL << n); state++)
                values.insert(cut_cost(state, edges));
            return values;
        }

        std::size_t cut_difference_count(std::size_t n, const Edges &edges)
        {
            const auto values = cut_values(n, edges);
            std::set<long> differences;
            for (std::size_t a : values)
                for (std::size_t b : values)
                    differences.insert(static_cast<long>(a) - static_cast<long>(b));
            return differences.size();
        }

        qc::QuantumComputation cost_circuit(std::size_t n, const Edges &edges, double gamma)
        {
            qc::QuantumComputation circuit(n);
            for (const auto &edge : edges)
                rzz(circuit, -gamma, edge.first, edge.second);
            return circuit;
        }

        qc::QuantumComputation prep_circuit(std::size_t n) { return hadamard_layer(n); }
    }
}
