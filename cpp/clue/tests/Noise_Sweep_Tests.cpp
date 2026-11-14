#include "NoiseTestSupport.hpp"

#include "noise/Basis.hpp"
#include "noise/Circuits.hpp"
#include "noise/Reduction.hpp"

using namespace noise;

ReductionOptions sweep_options()
{
    ReductionOptions options;
    options.samples = 4000;
    options.max_dim = 6;
    options.seed = 17;
    return options;
}

void defaults_follow_the_accuracy()
{
    ReductionOptions options;
    check(sample_count(options) == required_samples(gram_observations(options.max_dim), options.accuracy, options.confidence),
          "without --samples the count comes from Proposition 3");
    options.samples = 123;
    check(sample_count(options) == 123, "an explicit sample count wins");

    options = sweep_options();
    const auto result = run_reduction(grover::prep_circuit(2), grover::iteration_circuit(2, 3), 3, options);
    check_close(result.delta * result.delta, options.accuracy, 1e-12, "delta^2 defaults to the accuracy");
    check(result.samples == 4000, "the sample count is recorded");
    check(result.ambient_dim == 16, "density space of two qubits");
    check(result.gate_count == 18 && result.prep_gate_count == 6, "gate counts are recorded");

    options.max_dim = 0;
    check_throws<std::invalid_argument>([&] { run_reduction(grover::prep_circuit(2), grover::iteration_circuit(2, 3), 3, options); }, "max_dim = 0");
}

void sweep(const std::string &name, const qc::QuantumComputation &preparation, const qc::QuantumComputation &iteration,
           std::size_t target, std::size_t noise_free_dim)
{
    const ReductionOptions base = sweep_options();
    const auto grid = epsilon_grid(4, 1e-2);
    check(grid.front() == 0.0 && grid.back() == max_epsilon(), name + ": the sweep runs from no noise to a fully depolarising CZ");

    const double tol = 4 * std::sqrt(2 * 0.25 / static_cast<double>(base.samples));

    std::vector<ReductionResult> results;
    for (double epsilon : grid)
    {
        ReductionOptions options = base;
        options.epsilon = epsilon;
        results.push_back(run_reduction(preparation, iteration, target, options));
        const ReductionResult &result = results.back();
        const std::string at = name + " at epsilon=" + std::to_string(epsilon);

        check(result.closed, at + ": the reduction did not close within max_dim");
        check(result.reduced_dim >= 1 && result.reduced_dim <= base.max_dim, at + ": the dimension is out of range");
        check(result.residuals.size() == result.reduced_dim + 1, at + ": one residual per direction and the one that closed");
        check(result.purity > 0.0 && result.purity <= 1.0 + 1e-9, at + ": the purity is out of range");
        check(result.clean_probability >= 0.0 && result.clean_probability <= 1.0, at + ": the clean-run probability is out of range");
        check(!std::isnan(result.overlap_reduced), at + ": a closed reduction predicts the target overlap");

        if (epsilon <= 1.0)
        {
            check(result.reduced_dim == noise_free_dim, at + ": reduced to " + std::to_string(result.reduced_dim) +
                                                            ", the noise-free reduction is " + std::to_string(noise_free_dim));
            check_close(result.overlap_reduced, result.overlap_estimated, 0.05, at + ": target overlap from the reduced model");
        }
    }

    check_close(results.front().purity, 1.0, 1e-9, name + ": the noise-free state is pure");
    check(results.front().clean_probability == 1.0, name + ": a noise-free run is always clean");
    check_close(results.front().overlap_reduced, results.front().overlap_estimated, 1e-6, name + ": the noise-free reduced model is exact");

    for (std::size_t i = 1; i < results.size(); i++)
    {
        check(results[i].clean_probability < results[i - 1].clean_probability, name + ": more noise makes clean runs rarer");
        check(results[i].purity <= results[i - 1].purity + tol, name + ": more noise does not purify the prepared state");
    }
    check(results.back().purity < 0.9, name + ": a fully depolarising CZ leaves the prepared state visibly mixed");
    check(results.back().clean_probability < 0.01, name + ": with a fully depolarising CZ a clean run is rare");

    // the seed fixes the whole sweep
    ReductionOptions again = base;
    again.epsilon = grid[grid.size() - 2];
    const auto repeated = run_reduction(preparation, iteration, target, again);
    check(repeated.reduced_dim == results[grid.size() - 2].reduced_dim, name + ": the same seed gave a different dimension");
    check_close(repeated.purity, results[grid.size() - 2].purity, 1e-10, name + ": the same seed gave a different purity");
}

void grover_sweep()
{
    sweep("grover", grover::prep_circuit(2), grover::iteration_circuit(2, 3), 3, 3);
}

void maxcut_sweep()
{
    const auto edges = maxcut::random_graph(3, 1.0, 42);
    sweep("maxcut", maxcut::prep_circuit(3), maxcut::cost_circuit(3, edges, 1.0), 0, maxcut::cut_difference_count(3, edges));
}

int main()
{
    return run_tests({
        {"defaults_follow_the_accuracy", defaults_follow_the_accuracy},
        {"grover_sweep", grover_sweep},
        {"maxcut_sweep", maxcut_sweep},
    });
}
