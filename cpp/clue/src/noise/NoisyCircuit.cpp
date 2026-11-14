#include "noise/NoisyCircuit.hpp"

#include <stdexcept>
#include <string>

#include "dd/GateMatrixDefinitions.hpp"
#include "dd/Operations.hpp"

namespace noise
{
    NoisyCircuit::NoisyCircuit(const qc::QuantumComputation &eCircuit, double epsilon, dd::Package<> &ePackage, const ErrorRates &rates)
        : package(&ePackage), circuit(eCircuit)
    {
        const std::size_t n = this->circuit.getNqubits();
        if (n > ePackage.qubits())
            throw std::invalid_argument("The circuit has " + std::to_string(n) + " qubits but the package only supports " + std::to_string(ePackage.qubits()));
        if (epsilon < 0)
            throw std::invalid_argument("epsilon must be non-negative, was given " + std::to_string(epsilon));

        for (const auto &op : this->circuit)
        {
            const double lambda = epsilon * rates.of(*op); // throws for a gate outside the basis
            if (lambda > 1)
                throw std::invalid_argument("epsilon=" + std::to_string(epsilon) + " gives '" + basis_gate_name(*op) + "' a depolarising parameter " + std::to_string(lambda) + " > 1");
            this->lambdas.push_back(lambda);

            const auto used = op->getUsedQubits();
            this->gate_qubits.emplace_back(used.begin(), used.end());
        }

        for (const auto &op : this->circuit)
        {
            dd::mEdge gate = dd::getDD(op.get(), *this->package);
            this->package->incRef(gate);
            this->gate_dds.push_back(gate);
        }
        for (std::size_t q = 0; q < n; q++)
        {
            const auto target = static_cast<qc::Qubit>(q);
            std::array<dd::mEdge, 3> paulis = {
                this->package->makeGateDD(dd::X_MAT, n, target),
                this->package->makeGateDD(dd::Y_MAT, n, target),
                this->package->makeGateDD(dd::Z_MAT, n, target),
            };
            for (auto &pauli : paulis)
                this->package->incRef(pauli);
            this->pauli_dds.push_back(paulis);
        }
    }

    NoisyCircuit::~NoisyCircuit()
    {
        for (auto &gate : this->gate_dds)
            this->package->decRef(gate);
        for (auto &paulis : this->pauli_dds)
            for (auto &pauli : paulis)
                this->package->decRef(pauli);
    }

    double NoisyCircuit::clean_run_probability() const
    {
        double probability = 1.0;
        for (std::size_t gate = 0; gate < this->lambdas.size(); gate++)
        {
            const double strings = static_cast<double>(1UL << (2 * this->gate_qubits[gate].size())); // 4^k
            probability *= 1.0 - this->lambdas[gate] + this->lambdas[gate] / strings;
        }
        return probability;
    }

    std::vector<PauliError> NoisyCircuit::sample_errors(Rng &rng) const
    {
        static const char PAULIS[4] = {'I', 'X', 'Y', 'Z'};
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        std::uniform_int_distribution<int> pauli(0, 3);

        std::vector<PauliError> errors;
        for (std::size_t gate = 0; gate < this->lambdas.size(); gate++)
        {
            if (this->lambdas[gate] == 0.0 || uniform(rng) >= this->lambdas[gate])
                continue;
            for (qc::Qubit qubit : this->gate_qubits[gate])
            {
                const int drawn = pauli(rng);
                if (drawn != 0)
                    errors.push_back(PauliError{gate, qubit, PAULIS[drawn]});
            }
        }
        return errors;
    }

    qc::QuantumComputation NoisyCircuit::trajectory(const std::vector<PauliError> &errors) const
    {
        qc::QuantumComputation result(this->circuit.getNqubits());
        std::size_t next = 0, gate = 0;
        for (const auto &op : this->circuit)
        {
            result.emplace_back(op->clone());
            for (; next < errors.size() && errors[next].gate == gate; next++)
            {
                switch (errors[next].pauli)
                {
                case 'X':
                    result.x(errors[next].qubit);
                    break;
                case 'Y':
                    result.y(errors[next].qubit);
                    break;
                case 'Z':
                    result.z(errors[next].qubit);
                    break;
                default:
                    throw std::invalid_argument("A Pauli error must be X, Y or Z");
                }
            }
            gate++;
        }
        if (next != errors.size())
            throw std::invalid_argument("The errors must be ordered by gate and refer to gates of the circuit");
        return result;
    }

    dd::vEdge NoisyCircuit::apply(const dd::vEdge &state, const std::vector<PauliError> &errors) const
    {
        dd::vEdge current = state;
        this->package->incRef(current);

        const auto step = [&](const dd::mEdge &matrix)
        {
            dd::vEdge next = this->package->multiply(matrix, current);
            this->package->incRef(next);
            this->package->decRef(current);
            current = next;
        };

        std::size_t next_error = 0;
        for (std::size_t gate = 0; gate < this->gate_dds.size(); gate++)
        {
            step(this->gate_dds[gate]);
            for (; next_error < errors.size() && errors[next_error].gate == gate; next_error++)
            {
                const PauliError &error = errors[next_error];
                if (error.qubit >= this->pauli_dds.size())
                    throw std::invalid_argument("A Pauli error refers to a qubit outside the register");
                switch (error.pauli)
                {
                case 'X':
                    step(this->pauli_dds[error.qubit][0]);
                    break;
                case 'Y':
                    step(this->pauli_dds[error.qubit][1]);
                    break;
                case 'Z':
                    step(this->pauli_dds[error.qubit][2]);
                    break;
                default:
                    throw std::invalid_argument("A Pauli error must be X, Y or Z");
                }
            }
            this->package->garbageCollect();
        }
        if (next_error != errors.size())
        {
            this->package->decRef(current);
            throw std::invalid_argument("The errors must be ordered by gate and refer to gates of the circuit");
        }
        return current;
    }

    dd::vEdge NoisyCircuit::run(const dd::vEdge &state, Rng &rng) const
    {
        return this->apply(state, this->sample_errors(rng));
    }
}
