#include "NoiseTestSupport.hpp"

#include "noise/Basis.hpp"
#include "noise/Circuits.hpp"

using namespace noise;

Matrix oracle_matrix(std::size_t n, std::size_t target)
{
    Matrix result = identity(1UL << n);
    result[target][target] = -1.0;
    return result;
}

/* 2|s><s| - I */
Matrix diffuser_matrix(std::size_t n)
{
    const std::size_t N = 1UL << n;
    Matrix result(N, std::vector<std::complex<double>>(N, 2.0 / static_cast<double>(N)));
    for (std::size_t i = 0; i < N; i++)
        result[i][i] -= 1.0;
    return result;
}

void oracle_flips_the_target()
{
    for (std::size_t n = 1; n <= 4; n++)
        for (std::size_t target = 0; target < (1UL << n); target++)
        {
            const auto circuit = grover::oracle_circuit(n, target);
            check(in_basis(circuit), "the oracle leaves the basis");
            check_same_up_to_phase(unitary(circuit), oracle_matrix(n, target),
                                   "oracle n=" + std::to_string(n) + " target=" + std::to_string(target));
        }
}

void diffuser_reflects_about_the_uniform_state()
{
    for (std::size_t n = 1; n <= 4; n++)
    {
        const auto circuit = grover::diffuser_circuit(n);
        check(in_basis(circuit), "the diffuser leaves the basis");
        check_same_up_to_phase(unitary(circuit), diffuser_matrix(n), "diffuser n=" + std::to_string(n));
    }
}

void iteration_is_diffuser_times_oracle()
{
    for (std::size_t n = 2; n <= 4; n++)
    {
        const std::size_t target = (1UL << n) - 1;
        check_same_up_to_phase(unitary(grover::iteration_circuit(n, target)),
                               multiply(diffuser_matrix(n), oracle_matrix(n, target)),
                               "iteration n=" + std::to_string(n));
    }
    check_same_up_to_phase(unitary(grover::iteration_circuit(3, 2)),
                           multiply(diffuser_matrix(3), oracle_matrix(3, 2)), "iteration n=3 target=2");
}

void grover_gate_counts_and_iterations()
{
    check(grover::prep_circuit(3).getNops() == 9, "the 3-qubit preparation is 9 gates");
    // oracle on |11>: one cz. diffuser: 2*(2 h + 2 x) + cz = 17.
    check(grover::iteration_circuit(2, 3).getNops() == 18, "the 2-qubit iteration is 18 gates");
    check(grover::optimal_iterations(1) == 1, "at least one iteration");
    check(grover::optimal_iterations(2) == 1, "floor(pi/4*2) = 1");
    check(grover::optimal_iterations(3) == 2, "floor(pi/4*sqrt(8)) = 2");
    check(grover::optimal_iterations(6) == 6, "floor(pi/4*8) = 6");
    check_throws<std::invalid_argument>([] { grover::iteration_circuit(2, 4); }, "target out of range");
}

void random_graph_density()
{
    const auto complete = maxcut::random_graph(4, 1.0, 42);
    check(complete.size() == 6, "density 1 gives the complete graph");
    check(complete[0] == std::make_pair<qc::Qubit, qc::Qubit>(0, 1), "edges are enumerated in order");

    const auto sparse = maxcut::random_graph(4, 0.0, 42);
    check(sparse.size() == 1, "an empty graph falls back to one edge");
    check(maxcut::random_graph(1, 1.0, 42).empty(), "one vertex has no edges");

    check(maxcut::random_graph(6, 0.5, 7) == maxcut::random_graph(6, 0.5, 7), "the graph is a function of the seed");
}

void cut_counts()
{
    const maxcut::Edges triangle = {{0, 1}, {0, 2}, {1, 2}};
    check(maxcut::cut_cost(0b000, triangle) == 0, "nothing is cut by the trivial partition");
    check(maxcut::cut_cost(0b001, triangle) == 2, "one vertex against two cuts two edges");
    check(maxcut::cut_values(3, triangle) == std::set<std::size_t>({0, 2}), "the triangle cuts 0 or 2 edges");
    check(maxcut::cut_difference_count(3, triangle) == 3, "differences -2, 0, 2");

    const maxcut::Edges single = {{0, 1}};
    check(maxcut::cut_difference_count(2, single) == 3, "differences -1, 0, 1");

    // K4: cuts 0, 3, 4, so differences 0, +-1, +-3, +-4
    check(maxcut::cut_difference_count(4, maxcut::random_graph(4, 1.0, 42)) == 7, "K4 has 7 cut differences");
}

void cost_circuit_is_the_cut_exponential()
{
    const double gamma = 1.0;
    for (std::size_t n = 2; n <= 4; n++)
        for (double density : {1.0, 0.5})
        {
            const auto edges = maxcut::random_graph(n, density, 42);
            const auto circuit = maxcut::cost_circuit(n, edges, gamma);
            check(in_basis(circuit), "the cost layer leaves the basis");
            check(circuit.getNops() == 15 * edges.size(), "one rzz of 15 gates per edge");

            Matrix want = identity(1UL << n);
            for (std::size_t state = 0; state < (1UL << n); state++)
                want[state][state] = std::polar(1.0, -gamma * static_cast<double>(maxcut::cut_cost(state, edges)));
            check_same_up_to_phase(unitary(circuit), want, "cost layer n=" + std::to_string(n));
        }
}

int main()
{
    return run_tests({
        {"oracle_flips_the_target", oracle_flips_the_target},
        {"diffuser_reflects_about_the_uniform_state", diffuser_reflects_about_the_uniform_state},
        {"iteration_is_diffuser_times_oracle", iteration_is_diffuser_times_oracle},
        {"grover_gate_counts_and_iterations", grover_gate_counts_and_iterations},
        {"random_graph_density", random_graph_density},
        {"cut_counts", cut_counts},
        {"cost_circuit_is_the_cut_exponential", cost_circuit_is_the_cut_exponential},
    });
}
