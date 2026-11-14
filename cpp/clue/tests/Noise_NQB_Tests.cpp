#include "NoiseTestSupport.hpp"

#include "noise/Basis.hpp"
#include "noise/Circuits.hpp"
#include "noise/NQB.hpp"
#include "noise/Stochastic.hpp"

using namespace noise;

typedef std::vector<double> Vector;

double dot(const Vector &a, const Vector &b)
{
    double result = 0.0;
    for (std::size_t i = 0; i < a.size(); i++)
        result += a[i] * b[i];
    return result;
}

std::vector<Vector> gram_of(const std::vector<Vector> &vectors)
{
    std::vector<Vector> gram(vectors.size(), Vector(vectors.size()));
    for (std::size_t j = 0; j < vectors.size(); j++)
        for (std::size_t i = 0; i < vectors.size(); i++)
            gram[j][i] = dot(vectors[j], vectors[i]);
    return gram;
}

/* v, Av, A^2 v, ... for a real matrix A. */
std::vector<Vector> krylov(const std::vector<Vector> &A, Vector v, std::size_t count)
{
    std::vector<Vector> result;
    for (std::size_t power = 0; power < count; power++)
    {
        result.push_back(v);
        Vector next(v.size(), 0.0);
        for (std::size_t i = 0; i < v.size(); i++)
            next[i] = dot(A[i], v);
        v = next;
    }
    return result;
}

const std::vector<Vector> A3 = {{0.5, -0.2, 0.1}, {0.3, 0.4, -0.6}, {0.0, 0.7, 0.2}};
const Vector V3 = {1.0, 0.5, -0.25};

void gram_schmidt_from_scalar_products()
{
    const ScalarProductNQB nqb(gram_of({{2, 0, 0}, {1, 1, 0}, {1, 1, 3}, {3, 1, 0}}), 1e-9);

    check(nqb.closed(), "a_3 lies in the span of the lower powers");
    check(nqb.dimension() == 3, "three independent powers");
    check(nqb.powers() == 4, "four powers were supplied");

    const std::vector<Vector> gamma = {{2, 0, 0}, {1, 1, 0}, {1, 1, 3}, {3, 1, 0}}; // the a_l are their own coordinates on e_1, e_2, e_3
    for (std::size_t l = 0; l < 4; l++)
        for (std::size_t k = 1; k <= 3; k++)
            check_close(nqb.gamma(l, k), gamma[l][k - 1], 1e-12, "gamma_{" + std::to_string(l) + "," + std::to_string(k) + "}");
    check_close(nqb.eta(1), 2.0, 1e-12, "eta_1");
    check_close(nqb.eta(2), 1.0, 1e-12, "eta_2");
    check_close(nqb.eta(3), 3.0, 1e-12, "eta_3");

    const Vector residuals = {4, 1, 9, 0};
    check(nqb.residuals().size() == 4, "one residual per basis element and the one that ended the recursion");
    for (std::size_t k = 0; k < 4; k++)
        check_close(nqb.residuals()[k], residuals[k], 1e-12, "eta_" + std::to_string(k + 1) + "^2");

    check_throws<std::out_of_range>([&] { nqb.gamma(0, 4); }, "gamma beyond the dimension");
    check_throws<std::out_of_range>([&] { nqb.gamma(4, 1); }, "gamma beyond the powers");
}

void the_reduced_matrix_continues_the_sequence()
{
    const auto powers = krylov(A3, V3, 12);
    const std::vector<Vector> supplied(powers.begin(), powers.begin() + 4); // rho .. A^3 rho: just enough to close
    const ScalarProductNQB nqb(gram_of(supplied), 1e-9);
    check(nqb.closed() && nqb.dimension() == 3, "a generic 3x3 system has a 3-dimensional Krylov space");

    const auto C = nqb.reduced_matrix();
    check(C.size() == 3 && C[0].size() == 3, "C-hat is d x d");
    check_close(C[2][0], 0.0, 1e-12, "C-hat is upper Hessenberg");

    for (std::size_t j = 0; j < powers.size(); j++)
        for (std::size_t i = 0; i < powers.size(); i++)
            check_close(dot(nqb.coordinates(j), nqb.coordinates(i)), dot(powers[j], powers[i]), 1e-9,
                        "<A^" + std::to_string(j) + " rho, A^" + std::to_string(i) + " rho> from the reduced model");
}

void observables_follow_from_the_first_d_overlaps()
{
    const auto powers = krylov(A3, V3, 12);
    const std::vector<Vector> supplied(powers.begin(), powers.begin() + 4);
    const ScalarProductNQB nqb(gram_of(supplied), 1e-9);

    const Vector omega = {0.3, -1.1, 0.8};
    Vector overlaps;
    for (std::size_t l = 0; l < 3; l++)
        overlaps.push_back(dot(omega, powers[l]));

    for (std::size_t power = 0; power < powers.size(); power++)
        check_close(nqb.observable(overlaps, power), dot(omega, powers[power]), 1e-9, "<omega, A^" + std::to_string(power) + " rho>");

    check_throws<std::invalid_argument>([&] { nqb.basis_overlaps({1.0, 2.0}); }, "too few overlaps");
}

void too_few_powers_do_not_close()
{
    const auto powers = krylov(A3, V3, 2);
    const ScalarProductNQB nqb(gram_of(powers), 1e-9);
    check(!nqb.closed(), "two powers of a 3-dimensional sequence cannot close");
    check(nqb.dimension() == 2, "the dimension is then the number of powers, a lower bound");
    check_throws<std::logic_error>([&] { nqb.reduced_matrix(); }, "reduced matrix without closure");
    nqb.coordinates(1); // a supplied power needs no reduced matrix
    check_throws<std::logic_error>([&] { nqb.coordinates(5); }, "continuing without closure");
}

void delta_is_the_absorption_threshold()
{
    const std::vector<Vector> vectors = {{1, 0, 0}, {1, 1, 0}, {2, 1, 1e-3}, {0, 0, 1}};
    check(ScalarProductNQB(gram_of(vectors), 1e-2).dimension() == 2, "a residual of norm 1e-3 is below delta = 1e-2");
    check(ScalarProductNQB(gram_of(vectors), 1e-2).closed(), "and ends the recursion");
    check(ScalarProductNQB(gram_of(vectors), 1e-4).dimension() == 3, "a residual of norm 1e-3 is above delta = 1e-4");
}

void malformed_input_is_rejected()
{
    check_throws<std::invalid_argument>([] { ScalarProductNQB({}, 1e-6); }, "empty Gram matrix");
    check_throws<std::invalid_argument>([] { ScalarProductNQB({{1, 0}, {0}}, 1e-6); }, "ragged Gram matrix");
    check_throws<std::invalid_argument>([] { ScalarProductNQB({{1}}, -1.0); }, "negative delta");
}

void noise_free_grover_reduces_to_three()
{
    for (std::size_t n = 2; n <= 5; n++)
    {
        StochasticSimulator simulator(grover::prep_circuit(n), grover::iteration_circuit(n, (1UL << n) - 1), 0.0, 1);
        const ScalarProductNQB nqb(simulator.estimate(6, 1).gram, 1e-6);
        check(nqb.closed(), "noise-free Grover closes");
        check(nqb.dimension() == 3, "noise-free Grover on " + std::to_string(n) + " qubits reduced to " + std::to_string(nqb.dimension()));
    }
}

void noise_free_maxcut_reduces_to_the_cut_differences()
{
    for (std::size_t n = 2; n <= 5; n++)
        for (double density : {1.0, 0.5})
        {
            const auto edges = maxcut::random_graph(n, density, 42);
            const std::size_t predicted = maxcut::cut_difference_count(n, edges);
            StochasticSimulator simulator(maxcut::prep_circuit(n), maxcut::cost_circuit(n, edges, 1.0), 0.0, 1);
            const ScalarProductNQB nqb(simulator.estimate(predicted + 2, 1).gram, 1e-6);
            check(nqb.closed(), "the noise-free cost layer closes");
            check(nqb.dimension() == predicted, "noise-free MaxCut on " + std::to_string(n) + " vertices reduced to " +
                                                    std::to_string(nqb.dimension()) + ", predicted " + std::to_string(predicted));
        }
}

void the_reduced_model_reproduces_grover()
{
    const std::size_t n = 4, target = 11, steps = 3;
    StochasticSimulator simulator(grover::prep_circuit(n), grover::iteration_circuit(n, target), 0.0, 1);
    const auto estimate = simulator.estimate(steps, 1, {simulator.basis_state(target)});
    const ScalarProductNQB nqb(estimate.gram, 1e-6);
    check(nqb.closed() && nqb.dimension() == 3, "three powers and the closing one");

    const double theta = std::asin(1.0 / std::sqrt(static_cast<double>(1UL << n)));
    for (std::size_t k = 0; k <= 40; k++)
    {
        const double want = std::pow(std::sin((2.0 * static_cast<double>(k) + 1.0) * theta), 2);
        check_close(nqb.observable(estimate.overlaps[0], k), want, 1e-7, "success probability after " + std::to_string(k) + " iterations");
    }
}

std::vector<Matrix> exact_powers(const qc::QuantumComputation &preparation, const qc::QuantumComputation &iteration, double epsilon, std::size_t steps)
{
    const auto rates = IBM_BOSTON.scaled(epsilon);
    const auto rate = [&](const qc::Operation &op) { return rates.of(op); };
    std::vector<Matrix> powers = {exact_channel(preparation, rate, zero_density(preparation.getNqubits()))};
    for (std::size_t step = 0; step < steps; step++)
        powers.push_back(exact_channel(iteration, rate, powers.back()));
    return powers;
}

void the_reduced_model_reproduces_the_exact_noisy_channel(const std::string &name, const qc::QuantumComputation &preparation,
                                                          const qc::QuantumComputation &iteration, double epsilon, std::size_t target)
{
    const std::size_t ambient = 1UL << (2 * preparation.getNqubits());
    const std::size_t steps = ambient + 6;
    const auto exact = exact_powers(preparation, iteration, epsilon, steps);

    std::vector<Vector> gram(ambient + 1, Vector(ambient + 1));
    for (std::size_t j = 0; j <= ambient; j++)
        for (std::size_t i = 0; i <= ambient; i++)
            gram[j][i] = frobenius(exact[j], exact[i]).real();

    const ScalarProductNQB nqb(gram, 1e-4);
    check(nqb.closed(), name + ": the Krylov sequence closes within the ambient dimension");
    check(nqb.dimension() > 3, name + ": noise adds directions to the noise-free reduction");

    Vector overlaps;
    for (std::size_t l = 0; l < nqb.dimension(); l++)
        overlaps.push_back(exact[l][target][target].real());
    for (std::size_t power = 0; power <= steps; power++)
        check_close(nqb.observable(overlaps, power), exact[power][target][target].real(), 1e-3,
                    name + ": <omega, A^" + std::to_string(power) + " rho> with d = " + std::to_string(nqb.dimension()));
}

void exact_noisy_grover()
{
    the_reduced_model_reproduces_the_exact_noisy_channel("grover", grover::prep_circuit(2), grover::iteration_circuit(2, 3), 100.0, 3);
}

void exact_noisy_maxcut()
{
    const auto edges = maxcut::random_graph(2, 1.0, 42);
    the_reduced_model_reproduces_the_exact_noisy_channel("maxcut", maxcut::prep_circuit(2), maxcut::cost_circuit(2, edges, 1.0), 100.0, 0);
}

int main()
{
    return run_tests({
        {"gram_schmidt_from_scalar_products", gram_schmidt_from_scalar_products},
        {"the_reduced_matrix_continues_the_sequence", the_reduced_matrix_continues_the_sequence},
        {"observables_follow_from_the_first_d_overlaps", observables_follow_from_the_first_d_overlaps},
        {"too_few_powers_do_not_close", too_few_powers_do_not_close},
        {"delta_is_the_absorption_threshold", delta_is_the_absorption_threshold},
        {"malformed_input_is_rejected", malformed_input_is_rejected},
        {"noise_free_grover_reduces_to_three", noise_free_grover_reduces_to_three},
        {"noise_free_maxcut_reduces_to_the_cut_differences", noise_free_maxcut_reduces_to_the_cut_differences},
        {"the_reduced_model_reproduces_grover", the_reduced_model_reproduces_grover},
        {"exact_noisy_grover", exact_noisy_grover},
        {"exact_noisy_maxcut", exact_noisy_maxcut},
    });
}
