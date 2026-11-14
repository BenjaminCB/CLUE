#ifndef CLUE_NOISE_BASIS_H
#define CLUE_NOISE_BASIS_H

#include <cstddef>
#include <string>
#include <vector>

#include "QuantumComputation.hpp"

namespace noise
{
    struct ErrorRates
    {
        double rz;
        double sx;
        double x;
        double cz;

        double of(const qc::Operation &op) const;
        /* The largest of the four rates. */
        double max() const;
        ErrorRates scaled(double epsilon) const;
    };

    inline constexpr ErrorRates IBM_BOSTON{0.0, 1.552e-4, 1.552e-4, 1.206e-3};

    double max_epsilon(const ErrorRates &rates = IBM_BOSTON);

    std::vector<double> epsilon_grid(std::size_t points, double eps_min, double eps_max = -1.0, const ErrorRates &rates = IBM_BOSTON);

    std::string basis_gate_name(const qc::Operation &op);
    /* Whether a circuit consists of basis gates only. */
    bool in_basis(const qc::QuantumComputation &circuit);

    /* The basis gates themselves. */
    void rz(qc::QuantumComputation &circuit, double theta, qc::Qubit q);
    void sx(qc::QuantumComputation &circuit, qc::Qubit q);
    void x(qc::QuantumComputation &circuit, qc::Qubit q);
    void cz(qc::QuantumComputation &circuit, qc::Qubit a, qc::Qubit b);

    /* H = RZ(pi/2) SX RZ(pi/2): 3 gates. */
    void h(qc::QuantumComputation &circuit, qc::Qubit q);
    /* CX = H(target) CZ H(target): 7 gates. */
    void cx(qc::QuantumComputation &circuit, qc::Qubit control, qc::Qubit target);
    void rzz(qc::QuantumComputation &circuit, double theta, qc::Qubit a, qc::Qubit b);
    void cp(qc::QuantumComputation &circuit, double lambda, qc::Qubit control, qc::Qubit target);
    void mcp(qc::QuantumComputation &circuit, double lambda, const std::vector<qc::Qubit> &controls, qc::Qubit target);
    /* Multi-controlled X: H(target) MCP(pi) H(target). */
    void mcx(qc::QuantumComputation &circuit, const std::vector<qc::Qubit> &controls, qc::Qubit target);
    void mcz(qc::QuantumComputation &circuit, const std::vector<qc::Qubit> &qubits);

    qc::QuantumComputation hadamard_layer(std::size_t n);
}

#endif
