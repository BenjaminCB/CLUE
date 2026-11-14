#include "NoiseTestSupport.hpp"

#include "noise/Basis.hpp"
#include "noise/Circuits.hpp"
#include "noise/Stochastic.hpp"

using namespace noise;

std::vector<Matrix> exact_powers(const qc::QuantumComputation &preparation, const qc::QuantumComputation &iteration, double epsilon, std::size_t steps)
{
    const auto rates = IBM_BOSTON.scaled(epsilon);
    const auto rate = [&](const qc::Operation &op) { return rates.of(op); };
    std::vector<Matrix> powers = {exact_channel(preparation, rate, zero_density(preparation.getNqubits()))};
    for (std::size_t step = 0; step < steps; step++)
        powers.push_back(exact_channel(iteration, rate, powers.back()));
    return powers;
}

void sample_count_follows_hoeffding()
{
    // log(2*1/0.05) / (2*0.1^2) = 184.44...
    check(required_samples(1, 0.1, 0.05) == 185, "M for one observation");
    // log(2*10/0.01) / (2*0.01^2) = 38004.5...
    check(required_samples(10, 0.01, 0.01) == 38005, "M for ten observations");
    check(required_samples(10, 0.01, 0.01) > required_samples(1, 0.01, 0.01), "more observations need more samples");
    check(gram_observations(0) == 1, "a single power has one scalar product");
    check(gram_observations(3) == 10, "powers 0..3 have 10 scalar products");
    check_throws<std::invalid_argument>([] { required_samples(0, 0.1, 0.1); }, "no observations");
    check_throws<std::invalid_argument>([] { required_samples(1, 0.0, 0.1); }, "zero accuracy");
    check_throws<std::invalid_argument>([] { required_samples(1, 0.1, 1.0); }, "confidence 1");
}

void a_run_has_one_state_per_power()
{
    const std::size_t n = 3, target = 7, steps = 4;
    const auto preparation = grover::prep_circuit(n);
    const auto iteration = grover::iteration_circuit(n, target);
    StochasticSimulator simulator(preparation, iteration, 0.0, 1);
    auto &package = simulator.package();

    auto states = simulator.run(steps);
    check(states.size() == steps + 1, "steps + 1 states");

    // Without noise the run is the ideal sequence G^l H|0>.
    auto ideal = package.makeZeroState(n);
    package.incRef(ideal);
    auto next = dd::simulate(&preparation, ideal, package);
    package.decRef(ideal);
    ideal = next;
    for (std::size_t l = 0; l <= steps; l++)
    {
        check_close(package.fidelity(states[l], ideal), 1.0, 1e-9, "state after " + std::to_string(l) + " iterations");
        next = dd::simulate(&iteration, ideal, package);
        package.decRef(ideal);
        ideal = next;
    }
    simulator.release(states);
    check(states.empty(), "release clears the run");
}

void noisy_runs_stay_normalised()
{
    StochasticSimulator simulator(grover::prep_circuit(3), grover::iteration_circuit(3, 7), 300.0, 4);
    for (int run = 0; run < 20; run++)
    {
        auto states = simulator.run(3);
        for (auto &state : states)
            check_close(simulator.package().fidelity(state, state), 1.0, 1e-9, "norm of a noisy run");
        simulator.release(states);
    }
}

void noise_free_estimates_are_exact()
{
    const std::size_t n = 2, target = 3, steps = 5;
    const auto preparation = grover::prep_circuit(n);
    const auto iteration = grover::iteration_circuit(n, target);
    const auto exact = exact_powers(preparation, iteration, 0.0, steps);

    StochasticSimulator simulator(preparation, iteration, 0.0, 1);
    const auto estimate = simulator.estimate(steps, 1, {simulator.basis_state(target)});

    check(estimate.samples == 1, "sample count is recorded");
    check(estimate.gram.size() == steps + 1 && estimate.overlaps.size() == 1, "shape of the estimate");
    for (std::size_t j = 0; j <= steps; j++)
    {
        check_close(estimate.gram[j][j], 1.0, 1e-9, "a pure state has purity 1");
        for (std::size_t i = 0; i <= steps; i++)
            check_close(estimate.gram[j][i], frobenius(exact[j], exact[i]).real(), 1e-9, "noise-free scalar product");
        check_close(estimate.overlaps[0][j], exact[j][target][target].real(), 1e-9, "noise-free overlap with the target");
    }
    check_close(estimate.overlaps[0][1], 1.0, 1e-9, "one iteration finds the target among four");
}

void estimates_converge_to_the_exact_scalar_products(const std::string &name, const qc::QuantumComputation &preparation,
                                                     const qc::QuantumComputation &iteration, double epsilon, std::size_t target)
{
    const std::size_t steps = 4, samples = 20000;
    const auto exact = exact_powers(preparation, iteration, epsilon, steps);
    check(frobenius(exact[steps], exact[steps]).real() < 0.8, name + ": the noise is too weak for this test to mean anything");

    StochasticSimulator simulator(preparation, iteration, epsilon, 2024);
    const auto estimate = simulator.estimate(steps, samples, {simulator.basis_state(target)});

    const double tol = 5 * std::sqrt(0.25 / static_cast<double>(samples));
    for (std::size_t j = 0; j <= steps; j++)
    {
        for (std::size_t i = 0; i <= steps; i++)
        {
            check(estimate.gram[j][i] == estimate.gram[i][j], name + ": the estimated Gram matrix is symmetric");
            check(estimate.gram[j][i] >= 0.0 && estimate.gram[j][i] <= 1.0, name + ": scalar products of density matrices lie in [0, 1]");
            check_close(estimate.gram[j][i], frobenius(exact[j], exact[i]).real(), tol,
                        name + ": <A^" + std::to_string(j) + " rho, A^" + std::to_string(i) + " rho>");
        }
        check_close(estimate.overlaps[0][j], exact[j][target][target].real(), tol, name + ": overlap with the target at power " + std::to_string(j));
    }
}

void grover_estimates_converge()
{
    estimates_converge_to_the_exact_scalar_products("grover", grover::prep_circuit(2), grover::iteration_circuit(2, 3), 100.0, 3);
}

void maxcut_estimates_converge()
{
    const auto edges = maxcut::random_graph(3, 1.0, 42);
    estimates_converge_to_the_exact_scalar_products("maxcut", maxcut::prep_circuit(3), maxcut::cost_circuit(3, edges, 1.0), 60.0, 0);
}

void the_seed_fixes_the_estimate()
{
    const auto preparation = grover::prep_circuit(2);
    const auto iteration = grover::iteration_circuit(2, 3);
    StochasticSimulator first(preparation, iteration, 100.0, 9), second(preparation, iteration, 100.0, 9), other(preparation, iteration, 100.0, 10);
    const auto a = first.estimate(3, 200), b = second.estimate(3, 200), c = other.estimate(3, 200);
    check(a.gram == b.gram, "the same seed gave different estimates");
    check(a.gram != c.gram, "different seeds gave the same estimate");
}

void mismatched_registers_are_rejected()
{
    check_throws<std::invalid_argument>([] { StochasticSimulator(grover::prep_circuit(2), grover::iteration_circuit(3, 7), 1.0, 1); },
                                        "preparation and iteration of different sizes");
    StochasticSimulator simulator(grover::prep_circuit(2), grover::iteration_circuit(2, 3), 1.0, 1);
    check_throws<std::invalid_argument>([&] { simulator.estimate(2, 0); }, "zero samples");
    check_throws<std::invalid_argument>([&] { simulator.basis_state(4); }, "basis state out of range");
}

int main()
{
    return run_tests({
        {"sample_count_follows_hoeffding", sample_count_follows_hoeffding},
        {"a_run_has_one_state_per_power", a_run_has_one_state_per_power},
        {"noisy_runs_stay_normalised", noisy_runs_stay_normalised},
        {"noise_free_estimates_are_exact", noise_free_estimates_are_exact},
        {"grover_estimates_converge", grover_estimates_converge},
        {"maxcut_estimates_converge", maxcut_estimates_converge},
        {"the_seed_fixes_the_estimate", the_seed_fixes_the_estimate},
        {"mismatched_registers_are_rejected", mismatched_registers_are_rejected},
    });
}
