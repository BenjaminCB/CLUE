#ifndef CLUE_NOISE_REDUCTION_H
#define CLUE_NOISE_REDUCTION_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "QuantumComputation.hpp"
#include "noise/Basis.hpp"
#include "noise/Stochastic.hpp"

namespace noise
{
    struct ReductionOptions
    {
        double epsilon = 1.0;
        double accuracy = 0.02;
        double confidence = 0.05;
        std::size_t samples = 0;
        double delta = -1.0;
        std::size_t max_dim = 8;
        std::uint64_t seed = 1;
        /* Worker threads; 0 is one per hardware thread. */
        std::size_t threads = 0;
        ErrorRates rates = IBM_BOSTON;
    };

    struct ReductionResult
    {
        std::size_t qubits = 0;
        std::size_t ambient_dim = 0;     // 4^n, the dimension of density space
        std::size_t reduced_dim = 0;     // d; only a lower bound if !closed
        bool closed = false;
        std::size_t samples = 0;
        double delta = 0.0;              // the threshold actually used
        double seconds = 0.0;            // wall-clock time of estimation and reduction
        std::size_t gate_count = 0;      // gates of the repeated unit
        std::size_t prep_gate_count = 0; // gates of the preparation
        double clean_probability = 0.0;  // probability that one repetition draws no error
        double purity = 0.0;             // tr(rho^2) of the prepared state, as estimated
        std::vector<double> residuals;   // eta_k^2 as computed
        std::size_t check_power = 0;
        double overlap_estimated = 0.0;
        double overlap_reduced = 0.0;
        Estimate estimate;
    };

    /* The number of samples the options ask for. */
    std::size_t sample_count(const ReductionOptions &options);

    ReductionResult run_reduction(const qc::QuantumComputation &preparation, const qc::QuantumComputation &iteration,
                                  std::size_t target_state, const ReductionOptions &options);
}

#endif
