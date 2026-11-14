#include "NoiseTestSupport.hpp"

#include "noise/Basis.hpp"

using noise::IBM_BOSTON;

const double PI = 3.14159265358979323846;

/* A fresh `n`-qubit circuit, filled in by `build`. */
qc::QuantumComputation circuit(std::size_t n, const std::function<void(qc::QuantumComputation &)> &build)
{
    qc::QuantumComputation result(n);
    build(result);
    return result;
}

void check_decomposition(std::size_t n, const std::string &what,
                         const std::function<void(qc::QuantumComputation &)> &ours,
                         const std::function<void(qc::QuantumComputation &)> &reference)
{
    const auto got = circuit(n, ours);
    check(noise::in_basis(got), what + ": emits a gate outside {cz, rz, sx, x}");
    check_same_up_to_phase(unitary(got), unitary(circuit(n, reference)), what);
}

void sx_squares_to_x()
{
    const auto twice = circuit(1, [](auto &c) { noise::sx(c, 0); noise::sx(c, 0); });
    check_same_up_to_phase(unitary(twice), unitary(circuit(1, [](auto &c) { c.x(0); })), "sx*sx");
}

void cz_is_symmetric()
{
    check_same_up_to_phase(unitary(circuit(2, [](auto &c) { noise::cz(c, 0, 1); })),
                           unitary(circuit(2, [](auto &c) { noise::cz(c, 1, 0); })), "cz");
}

void single_and_two_qubit_gates()
{
    check_decomposition(1, "h", [](auto &c) { noise::h(c, 0); }, [](auto &c) { c.h(0); });
    check_decomposition(3, "h on qubit 1", [](auto &c) { noise::h(c, 1); }, [](auto &c) { c.h(1); });
    check_decomposition(2, "cx(0,1)", [](auto &c) { noise::cx(c, 0, 1); }, [](auto &c) { c.cx(0, 1); });
    check_decomposition(2, "cx(1,0)", [](auto &c) { noise::cx(c, 1, 0); }, [](auto &c) { c.cx(1, 0); });
    check_decomposition(3, "cx(2,0)", [](auto &c) { noise::cx(c, 2, 0); }, [](auto &c) { c.cx(2, 0); });
    check_decomposition(2, "rzz(-0.6)", [](auto &c) { noise::rzz(c, -0.6, 0, 1); }, [](auto &c) { c.rzz(-0.6, 0, 1); });
    check_decomposition(3, "rzz(1.3) on (0,2)", [](auto &c) { noise::rzz(c, 1.3, 0, 2); }, [](auto &c) { c.rzz(1.3, 0, 2); });
    check_decomposition(2, "cp(0.9)", [](auto &c) { noise::cp(c, 0.9, 0, 1); }, [](auto &c) { c.cp(0.9, 0, 1); });
    check_decomposition(2, "cp(pi)", [](auto &c) { noise::cp(c, PI, 0, 1); }, [](auto &c) { c.cz(0, 1); });
}

void multi_controlled_gates()
{
    check_decomposition(3, "ccx(0,1;2)", [](auto &c) { noise::mcx(c, {0, 1}, 2); },
                        [](auto &c) { c.mcx(qc::Controls{0, 1}, 2); });
    check_decomposition(3, "ccx(2,0;1)", [](auto &c) { noise::mcx(c, {2, 0}, 1); },
                        [](auto &c) { c.mcx(qc::Controls{2, 0}, 1); });
    check_decomposition(3, "ccx(1,2;0)", [](auto &c) { noise::mcx(c, {1, 2}, 0); },
                        [](auto &c) { c.mcx(qc::Controls{1, 2}, 0); });
    check_decomposition(5, "mcx(0,1,2,3;4)", [](auto &c) { noise::mcx(c, {0, 1, 2, 3}, 4); },
                        [](auto &c) { c.mcx(qc::Controls{0, 1, 2, 3}, 4); });
    check_decomposition(4, "mcp(0.7)", [](auto &c) { noise::mcp(c, 0.7, {0, 1, 2}, 3); },
                        [](auto &c) { c.mcp(0.7, qc::Controls{0, 1, 2}, 3); });
}

/* MCZ is a phase flip on |1...1> and nothing else. */
void mcz_flips_only_the_all_ones_state()
{
    for (std::size_t n = 1; n <= 5; n++)
    {
        std::vector<qc::Qubit> qubits;
        for (std::size_t q = 0; q < n; q++)
            qubits.push_back(static_cast<qc::Qubit>(q));

        const auto got = circuit(n, [&](auto &c) { noise::mcz(c, qubits); });
        check(noise::in_basis(got), "mcz emits a gate outside the basis");

        Matrix want = identity(1UL << n);
        want[(1UL << n) - 1][(1UL << n) - 1] = -1.0;
        check_same_up_to_phase(unitary(got), want, "mcz on " + std::to_string(n) + " qubits");
    }
}

void gate_counts()
{
    check(circuit(1, [](auto &c) { noise::h(c, 0); }).getNops() == 3, "h is 3 gates");
    check(circuit(2, [](auto &c) { noise::cx(c, 0, 1); }).getNops() == 7, "cx is 7 gates");
    check(circuit(2, [](auto &c) { noise::rzz(c, 0.3, 0, 1); }).getNops() == 15, "rzz is 15 gates");
    check(circuit(2, [](auto &c) { noise::mcz(c, {0, 1}); }).getNops() == 1, "mcz on 2 qubits is one cz");
    check(noise::hadamard_layer(4).getNops() == 12, "the hadamard layer is 3 gates per qubit");
}

void hadamard_layer_is_h_on_every_qubit()
{
    check_same_up_to_phase(unitary(noise::hadamard_layer(3)),
                           unitary(circuit(3, [](auto &c) { c.h(0); c.h(1); c.h(2); })), "hadamard layer");
}

void error_rates_come_from_the_table()
{
    const auto gates = circuit(2, [](auto &c) { noise::rz(c, 0.1, 0); noise::sx(c, 0); noise::x(c, 1); noise::cz(c, 0, 1); });
    const std::vector<std::string> names = {"rz", "sx", "x", "cz"};
    const std::vector<double> rates = {IBM_BOSTON.rz, IBM_BOSTON.sx, IBM_BOSTON.x, IBM_BOSTON.cz};
    std::size_t i = 0;
    for (const auto &op : gates)
    {
        check(noise::basis_gate_name(*op) == names[i], "wrong name for " + names[i]);
        check(IBM_BOSTON.of(*op) == rates[i], "wrong rate for " + names[i]);
        i++;
    }
    check(IBM_BOSTON.rz == 0.0, "rz is a virtual gate and cannot fail");

    const auto scaled = IBM_BOSTON.scaled(10.0);
    check_close(scaled.cz, 1.206e-2, 1e-15, "scaled cz rate");
    check_close(scaled.sx, 1.552e-3, 1e-15, "scaled sx rate");
}

void gates_outside_the_basis_are_rejected()
{
    const auto with_h = circuit(1, [](auto &c) { c.h(0); });
    check(!noise::in_basis(with_h), "h is not a basis gate");
    check_throws<std::invalid_argument>([&] { IBM_BOSTON.of(**with_h.begin()); }, "rate of h");

    const auto with_cx = circuit(2, [](auto &c) { c.cx(0, 1); });
    check(!noise::in_basis(with_cx), "cx is not a basis gate");

    const auto with_ccz = circuit(3, [](auto &c) { c.mcz(qc::Controls{0, 1}, 2); });
    check(!noise::in_basis(with_ccz), "ccz is not a basis gate");
}

void max_epsilon_saturates_cz()
{
    const double eps = noise::max_epsilon();
    check(eps * IBM_BOSTON.cz <= 1.0, "max_epsilon pushes cz past 1");
    check_close(eps * IBM_BOSTON.cz, 1.0, 1e-12, "max_epsilon leaves cz at 1");
}

void epsilon_grid_shape()
{
    const auto grid = noise::epsilon_grid(25, 1e-5);
    check(grid.size() == 27, "25 geometric points plus 0 and 1");
    check(grid.front() == 0.0, "the grid starts at the noise-free 0");
    check(grid.back() == noise::max_epsilon(), "the grid ends where cz saturates");
    check(grid[1] == 1e-5, "the smallest non-zero value is eps_min");
    bool has_one = false;
    for (std::size_t i = 0; i < grid.size(); i++)
    {
        has_one = has_one || grid[i] == 1.0;
        if (i > 0)
            check(grid[i] > grid[i - 1], "the grid is strictly increasing");
    }
    check(has_one, "the grid contains the device as reported");

    const auto plain = noise::epsilon_grid(5, 1e-2, 1e2);
    const std::vector<double> want = {0.0, 1e-2, 1e-1, 1.0, 1e1, 1e2};
    check(plain.size() == want.size(), "5 points from 1e-2 to 1e2, with 1 already among them");
    for (std::size_t i = 0; i < want.size(); i++)
        check_close(plain[i], want[i], 1e-9 * (1 + want[i]), "geometric grid");
}

int main()
{
    return run_tests({
        {"sx_squares_to_x", sx_squares_to_x},
        {"cz_is_symmetric", cz_is_symmetric},
        {"single_and_two_qubit_gates", single_and_two_qubit_gates},
        {"multi_controlled_gates", multi_controlled_gates},
        {"mcz_flips_only_the_all_ones_state", mcz_flips_only_the_all_ones_state},
        {"gate_counts", gate_counts},
        {"hadamard_layer_is_h_on_every_qubit", hadamard_layer_is_h_on_every_qubit},
        {"error_rates_come_from_the_table", error_rates_come_from_the_table},
        {"gates_outside_the_basis_are_rejected", gates_outside_the_basis_are_rejected},
        {"max_epsilon_saturates_cz", max_epsilon_saturates_cz},
        {"epsilon_grid_shape", epsilon_grid_shape},
    });
}
