#include "noise/Reduction.hpp"

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "noise/NQB.hpp"

namespace noise
{
    std::size_t sample_count(const ReductionOptions &options)
    {
        if (options.samples > 0)
            return options.samples;
        return required_samples(gram_observations(options.max_dim), options.accuracy, options.confidence);
    }

    ReductionResult run_reduction(const qc::QuantumComputation &preparation, const qc::QuantumComputation &iteration,
                                  std::size_t target_state, const ReductionOptions &options)
    {
        if (options.max_dim == 0)
            throw std::invalid_argument("max_dim must be at least 1");

        ReductionResult result;
        result.qubits = iteration.getNqubits();
        result.ambient_dim = 1UL << (2 * result.qubits);
        result.samples = sample_count(options);
        result.delta = options.delta >= 0 ? options.delta : std::sqrt(options.accuracy);
        result.gate_count = iteration.getNops();
        result.prep_gate_count = preparation.getNops();

        const auto start = std::chrono::steady_clock::now();
        result.estimate = estimate_parallel(preparation, iteration, options.epsilon, options.seed, options.max_dim,
                                            result.samples, {target_state}, options.threads, options.rates);
        const ScalarProductNQB nqb(result.estimate.gram, result.delta);
        result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        result.reduced_dim = nqb.dimension();
        result.closed = nqb.closed();
        result.residuals = nqb.residuals();
        result.purity = result.estimate.gram[0][0];

        {
            auto package = std::make_unique<dd::Package<>>(result.qubits);
            result.clean_probability = NoisyCircuit(iteration, options.epsilon, *package, options.rates).clean_run_probability();
        }

        result.check_power = options.max_dim;
        result.overlap_estimated = result.estimate.overlaps[0][options.max_dim];
        result.overlap_reduced = std::numeric_limits<double>::quiet_NaN();
        if (result.closed)
        {
            const std::size_t d = result.reduced_dim;
            std::vector<std::vector<double>> leading(d + 1, std::vector<double>(d + 1));
            for (std::size_t j = 0; j <= d; j++)
                for (std::size_t i = 0; i <= d; i++)
                    leading[j][i] = result.estimate.gram[j][i];
            const ScalarProductNQB model(leading, result.delta);
            if (model.closed() && model.dimension() == d)
                result.overlap_reduced = model.observable(result.estimate.overlaps[0], options.max_dim);
        }
        return result;
    }
}
