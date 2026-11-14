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

void mostly_clean_runs_converge()
{
    const std::size_t n = 2, target = 3, steps = 4, samples = 40000;
    const double epsilon = 20.0;
    const auto preparation = grover::prep_circuit(n);
    const auto iteration = grover::iteration_circuit(n, target);
    const auto exact = exact_powers(preparation, iteration, epsilon, steps);

    StochasticSimulator simulator(preparation, iteration, epsilon, 77);
    check(simulator.iteration().clean_run_probability() > 0.9, "the noise is too strong to exercise the shortcut");
    const auto serial = simulator.estimate(steps, samples, {simulator.basis_state(target)});
    const auto parallel = estimate_parallel(preparation, iteration, epsilon, 78, steps, samples, {target});

    const double tol = 5 * std::sqrt(0.25 / static_cast<double>(samples));
    for (std::size_t j = 0; j <= steps; j++)
    {
        for (std::size_t i = 0; i <= steps; i++)
        {
            const double want = frobenius(exact[j], exact[i]).real();
            check_close(serial.gram[j][i], want, tol, "serial <A^" + std::to_string(j) + " rho, A^" + std::to_string(i) + " rho>");
            check_close(parallel.gram[j][i], want, tol, "parallel <A^" + std::to_string(j) + " rho, A^" + std::to_string(i) + " rho>");
        }
        check_close(serial.overlaps[0][j], exact[j][target][target].real(), tol, "serial overlap at power " + std::to_string(j));
        check_close(parallel.overlaps[0][j], exact[j][target][target].real(), tol, "parallel overlap at power " + std::to_string(j));
    }
}

void the_parallel_estimate_does_not_depend_on_the_thread_count()
{
    const auto preparation = grover::prep_circuit(3);
    const auto iteration = grover::iteration_circuit(3, 7);
    const std::size_t samples = 1000; // not a multiple of the batch size
    const auto one = estimate_parallel(preparation, iteration, 100.0, 5, 3, samples, {7}, 1);
    const auto four = estimate_parallel(preparation, iteration, 100.0, 5, 3, samples, {7}, 4);
    const auto many = estimate_parallel(preparation, iteration, 100.0, 5, 3, samples, {7}, 0);
    const auto other = estimate_parallel(preparation, iteration, 100.0, 6, 3, samples, {7}, 4);

    check(one.samples == samples && four.samples == samples, "sample count is recorded");
    double seed_gap = 0.0;
    for (std::size_t j = 0; j < one.gram.size(); j++)
    {
        for (std::size_t i = 0; i < one.gram.size(); i++)
        {
            check_close(four.gram[j][i], one.gram[j][i], 1e-10, "1 and 4 threads disagree on the Gram matrix");
            check_close(many.gram[j][i], one.gram[j][i], 1e-10, "1 thread and one per core disagree on the Gram matrix");
            seed_gap = std::max(seed_gap, std::abs(other.gram[j][i] - one.gram[j][i]));
        }
        check_close(four.overlaps[0][j], one.overlaps[0][j], 1e-10, "1 and 4 threads disagree on the overlaps");
        check_close(many.overlaps[0][j], one.overlaps[0][j], 1e-10, "1 thread and one per core disagree on the overlaps");
    }
    check(seed_gap > 1e-4, "different seeds gave the same estimate");

    check_throws<std::invalid_argument>([&] { estimate_parallel(preparation, iteration, 100.0, 5, 3, 0); }, "zero samples");
    // an error inside a worker has to reach the caller
    check_throws<std::invalid_argument>([&] { estimate_parallel(preparation, iteration, 1e6, 5, 3, samples); }, "lambda > 1 in a worker");
    check_throws<std::invalid_argument>([&] { estimate_parallel(preparation, iteration, 1.0, 5, 3, samples, {8}); }, "target out of range in a worker");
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
        {"mostly_clean_runs_converge", mostly_clean_runs_converge},
        {"the_parallel_estimate_does_not_depend_on_the_thread_count", the_parallel_estimate_does_not_depend_on_the_thread_count},
        {"mismatched_registers_are_rejected", mismatched_registers_are_rejected},
    });
}
