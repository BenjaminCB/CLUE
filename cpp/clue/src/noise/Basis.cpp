#include "noise/Basis.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace noise
{
    namespace
    {
        const double PI = 3.14159265358979323846;
    }

    std::string basis_gate_name(const qc::Operation &op)
    {
        const auto controls = op.getNcontrols();
        const auto targets = op.getTargets().size();
        if (targets == 1)
        {
            switch (op.getType())
            {
            case qc::RZ:
                if (controls == 0)
                    return "rz";
                break;
            case qc::SX:
                if (controls == 0)
                    return "sx";
                break;
            case qc::X:
                if (controls == 0)
                    return "x";
                break;
            case qc::Z:
                if (controls == 1 && op.getControls().begin()->type == qc::Control::Type::Pos)
                    return "cz";
                break;
            default:
                break;
            }
        }
        throw std::invalid_argument("Not a gate of the basis {cz, rz, sx, x}: " + op.getName() + " with " + std::to_string(controls) + " control(s)");
    }

    bool in_basis(const qc::QuantumComputation &circuit)
    {
        for (const auto &op : circuit)
        {
            try
            {
                basis_gate_name(*op);
            }
            catch (const std::invalid_argument &)
            {
                return false;
            }
        }
        return true;
    }

    double ErrorRates::of(const qc::Operation &op) const
    {
        const std::string name = basis_gate_name(op);
        if (name == "rz")
            return this->rz;
        if (name == "sx")
            return this->sx;
        if (name == "x")
            return this->x;
        return this->cz;
    }

    double ErrorRates::max() const
    {
        return std::max({this->rz, this->sx, this->x, this->cz});
    }

    ErrorRates ErrorRates::scaled(double epsilon) const
    {
        return ErrorRates{epsilon * this->rz, epsilon * this->sx, epsilon * this->x, epsilon * this->cz};
    }

    double max_epsilon(const ErrorRates &rates)
    {
        const double largest = rates.max();
        double eps = 1.0 / largest;
        while (eps * largest > 1.0) // guard against rounding up past 1
            eps = std::nextafter(eps, 0.0);
        return eps;
    }

    std::vector<double> epsilon_grid(std::size_t points, double eps_min, double eps_max, const ErrorRates &rates)
    {
        if (eps_max < 0)
            eps_max = max_epsilon(rates);

        std::set<double> grid;
        const double ratio = points > 1 ? std::pow(eps_max / eps_min, 1.0 / static_cast<double>(points - 1)) : 1.0;
        for (std::size_t i = 0; i < points; i++)
            grid.insert(eps_min * std::pow(ratio, static_cast<double>(i)));
        if (!grid.empty())
        {
            grid.erase(std::prev(grid.end())); // the last power can round past eps_max
            grid.insert(eps_max);
        }
        grid.insert(0.0);
        grid.insert(1.0);
        return std::vector<double>(grid.begin(), grid.end());
    }

    void rz(qc::QuantumComputation &circuit, double theta, qc::Qubit q) { circuit.rz(theta, q); }
    void sx(qc::QuantumComputation &circuit, qc::Qubit q) { circuit.sx(q); }
    void x(qc::QuantumComputation &circuit, qc::Qubit q) { circuit.x(q); }
    void cz(qc::QuantumComputation &circuit, qc::Qubit a, qc::Qubit b) { circuit.cz(a, b); }

    void h(qc::QuantumComputation &circuit, qc::Qubit q)
    {
        rz(circuit, PI / 2, q);
        sx(circuit, q);
        rz(circuit, PI / 2, q);
    }

    void cx(qc::QuantumComputation &circuit, qc::Qubit control, qc::Qubit target)
    {
        h(circuit, target);
        cz(circuit, control, target);
        h(circuit, target);
    }

    void rzz(qc::QuantumComputation &circuit, double theta, qc::Qubit a, qc::Qubit b)
    {
        cx(circuit, a, b);
        rz(circuit, theta, b);
        cx(circuit, a, b);
    }

    void cp(qc::QuantumComputation &circuit, double lambda, qc::Qubit control, qc::Qubit target)
    {
        if (lambda == PI)
        {
            cz(circuit, control, target);
            return;
        }
        rz(circuit, lambda / 2, control);
        rz(circuit, lambda / 2, target);
        cx(circuit, control, target);
        rz(circuit, -lambda / 2, target);
        cx(circuit, control, target);
    }

    void mcp(qc::QuantumComputation &circuit, double lambda, const std::vector<qc::Qubit> &controls, qc::Qubit target)
    {
        if (controls.empty())
        {
            rz(circuit, lambda, target); // P(lambda) up to a global phase
            return;
        }
        if (controls.size() == 1)
        {
            cp(circuit, lambda, controls[0], target);
            return;
        }

        const qc::Qubit last = controls.back();
        const std::vector<qc::Qubit> rest(controls.begin(), controls.end() - 1);
        cp(circuit, lambda / 2, last, target);
        mcx(circuit, rest, last);
        cp(circuit, -lambda / 2, last, target);
        mcx(circuit, rest, last);
        mcp(circuit, lambda / 2, rest, target);
    }

    void mcx(qc::QuantumComputation &circuit, const std::vector<qc::Qubit> &controls, qc::Qubit target)
    {
        if (controls.empty())
        {
            x(circuit, target);
            return;
        }
        h(circuit, target);
        mcp(circuit, PI, controls, target);
        h(circuit, target);
    }

    void mcz(qc::QuantumComputation &circuit, const std::vector<qc::Qubit> &qubits)
    {
        if (qubits.empty())
            throw std::invalid_argument("A multi-controlled Z needs at least one qubit");
        const std::vector<qc::Qubit> controls(qubits.begin(), qubits.end() - 1);
        mcp(circuit, PI, controls, qubits.back());
    }

    qc::QuantumComputation hadamard_layer(std::size_t n)
    {
        qc::QuantumComputation circuit(n);
        for (std::size_t q = 0; q < n; q++)
            h(circuit, static_cast<qc::Qubit>(q));
        return circuit;
    }
}
