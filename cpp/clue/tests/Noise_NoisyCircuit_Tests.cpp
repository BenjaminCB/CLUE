#include "NoiseTestSupport.hpp"

#include <map>

#include "noise/Basis.hpp"
#include "noise/Circuits.hpp"
#include "noise/NoisyCircuit.hpp"

using namespace noise;

/* A small circuit using every basis gate. */
qc::QuantumComputation sample_circuit()
{
    qc::QuantumComputation circuit(2);
    h(circuit, 0);
    cx(circuit, 0, 1);
    x(circuit, 1);
    rz(circuit, 0.4, 0);
    sx(circuit, 1);
    cz(circuit, 0, 1);
    return circuit;
}

void every_gate_gets_its_scaled_rate()
{
    auto package_owner = make_package(2);
    dd::Package<> &package = *package_owner;
    const auto circuit = sample_circuit();
    const NoisyCircuit noisy(circuit, 10.0, package);

    check(noisy.qubits() == 2, "register size");
    check(noisy.gate_count() == circuit.getNops(), "one noisy gate per gate");
    std::size_t gate = 0;
    for (const auto &op : circuit)
        check_close(noisy.lambda(gate++), 10.0 * IBM_BOSTON.of(*op), 1e-15, "lambda of " + basis_gate_name(*op));
}

void epsilon_zero_is_the_ideal_circuit()
{
    auto package_owner = make_package(2);
    dd::Package<> &package = *package_owner;
    const auto circuit = sample_circuit();
    const NoisyCircuit noisy(circuit, 0.0, package);
    Rng rng(1);

    check_close(noisy.clean_run_probability(), 1.0, 0.0, "no noise, no errors");
    for (int run = 0; run < 20; run++)
        check(noisy.sample_errors(rng).empty(), "an error was drawn at epsilon = 0");

    auto zero = package.makeZeroState(2);
    package.incRef(zero);
    auto got = noisy.run(zero, rng);
    auto want = dd::simulate(&circuit, zero, package);
    check_close(package.fidelity(got, want), 1.0, 1e-10, "the noise-free run is the circuit");
    package.decRef(got);
    package.decRef(want);
}

void virtual_gates_never_fail()
{
    auto package_owner = make_package(1);
    dd::Package<> &package = *package_owner;
    qc::QuantumComputation circuit(1);
    for (int i = 0; i < 50; i++)
        rz(circuit, 0.1 * i, 0);
    const NoisyCircuit noisy(circuit, max_epsilon(), package);
    Rng rng(2);
    for (int run = 0; run < 100; run++)
        check(noisy.sample_errors(rng).empty(), "an rz gate failed");
}

void invalid_noise_is_rejected()
{
    auto package_owner = make_package(2);
    dd::Package<> &package = *package_owner;
    const auto circuit = sample_circuit();
    check_throws<std::invalid_argument>([&] { NoisyCircuit(circuit, 2 * max_epsilon(), package); }, "lambda > 1");
    check_throws<std::invalid_argument>([&] { NoisyCircuit(circuit, -1.0, package); }, "negative epsilon");

    qc::QuantumComputation outside(2);
    outside.h(0);
    check_throws<std::invalid_argument>([&] { NoisyCircuit(outside, 1.0, package); }, "gate outside the basis");

    auto small_owner = make_package(1);
    dd::Package<> &small = *small_owner;
    check_throws<std::invalid_argument>([&] { NoisyCircuit(circuit, 1.0, small); }, "package too small");
}

void the_same_seed_gives_the_same_run()
{
    auto package_owner = make_package(2);
    dd::Package<> &package = *package_owner;
    const NoisyCircuit noisy(sample_circuit(), 300.0, package);
    Rng first(7), second(7), other(8);
    bool differs = false;
    for (int run = 0; run < 50; run++)
    {
        const auto errors = noisy.sample_errors(first);
        check(errors == noisy.sample_errors(second), "the same seed gave different errors");
        differs = differs || !(errors == noisy.sample_errors(other));
    }
    check(differs, "different seeds gave the same 50 runs");
}

void apply_agrees_with_simulating_the_trajectory()
{
    const std::size_t n = 3;
    auto package_owner = make_package(n);
    dd::Package<> &package = *package_owner;
    const auto circuit = grover::iteration_circuit(n, 5);
    const NoisyCircuit noisy(circuit, 200.0, package);
    Rng rng(3);
    auto zero = package.makeZeroState(n);
    package.incRef(zero);

    std::size_t with_errors = 0;
    for (int run = 0; run < 40; run++)
    {
        const auto errors = noisy.sample_errors(rng);
        with_errors += errors.empty() ? 0 : 1;

        const auto trajectory = noisy.trajectory(errors);
        check(trajectory.getNops() == circuit.getNops() + errors.size(), "one extra gate per error");

        auto got = noisy.apply(zero, errors);
        auto want = dd::simulate(&trajectory, zero, package);
        check_close(package.fidelity(got, want), 1.0, 1e-9, "apply against the trajectory circuit");
        check_close(package.fidelity(got, got), 1.0, 1e-9, "a run keeps the state normalised");
        package.decRef(got);
        package.decRef(want);
    }
    check(with_errors > 10, "the test never exercised an error");
}

void errors_must_be_ordered_by_gate()
{
    auto package_owner = make_package(2);
    dd::Package<> &package = *package_owner;
    const NoisyCircuit noisy(sample_circuit(), 1.0, package);
    auto zero = package.makeZeroState(2);
    package.incRef(zero);
    const std::vector<PauliError> unordered = {{3, 0, 'X'}, {1, 0, 'Z'}};
    check_throws<std::invalid_argument>([&] { noisy.trajectory(unordered); }, "unordered errors in trajectory");
    check_throws<std::invalid_argument>([&] { noisy.apply(zero, unordered); }, "unordered errors in apply");
    const std::vector<PauliError> past_the_end = {{1000, 0, 'X'}};
    check_throws<std::invalid_argument>([&] { noisy.trajectory(past_the_end); }, "error after the last gate");
}

void pauli_strings_have_the_depolarising_weights()
{
    const int runs = 40000;
    const double lambda = 0.8;

    { // one qubit
        auto package_owner = make_package(1);
        dd::Package<> &package = *package_owner;
        qc::QuantumComputation circuit(1);
        x(circuit, 0);
        const NoisyCircuit noisy(circuit, lambda / IBM_BOSTON.x, package);
        check_close(noisy.clean_run_probability(), 1 - lambda + lambda / 4, 1e-12, "clean probability, 1 qubit");

        Rng rng(11);
        std::map<std::string, int> counts;
        for (int run = 0; run < runs; run++)
        {
            std::string key;
            for (const auto &error : noisy.sample_errors(rng))
                key += error.pauli;
            counts[key]++;
        }
        check(counts.size() == 4, "exactly I, X, Y, Z occur on one qubit");
        const double tol = 5 * std::sqrt(0.25 / runs);
        check_close(counts[""] / static_cast<double>(runs), 1 - lambda + lambda / 4, tol, "frequency of no error");
        for (const std::string pauli : {"X", "Y", "Z"})
            check_close(counts[pauli] / static_cast<double>(runs), lambda / 4, tol, "frequency of " + pauli);
    }

    { // two qubits
        auto package_owner = make_package(2);
        dd::Package<> &package = *package_owner;
        qc::QuantumComputation circuit(2);
        cz(circuit, 0, 1);
        const NoisyCircuit noisy(circuit, lambda / IBM_BOSTON.cz, package);
        check_close(noisy.clean_run_probability(), 1 - lambda + lambda / 16, 1e-12, "clean probability, 2 qubits");

        Rng rng(12);
        std::map<std::string, int> counts;
        for (int run = 0; run < runs; run++)
        {
            std::string key = "II";
            for (const auto &error : noisy.sample_errors(rng))
                key[error.qubit] = error.pauli;
            counts[key]++;
        }
        check(counts.size() == 16, "all 16 Pauli strings occur on two qubits");
        const double tol = 5 * std::sqrt(0.25 / runs);
        for (const auto &entry : counts)
            check_close(entry.second / static_cast<double>(runs), entry.first == "II" ? 1 - lambda + lambda / 16 : lambda / 16, tol,
                        "frequency of " + entry.first);
    }
}

void the_average_run_is_the_exact_channel()
{
    const std::size_t n = 2;
    const double epsilon = 150.0;
    const int runs = 40000;
    const auto circuit = sample_circuit();

    auto package_owner = make_package(n);
    dd::Package<> &package = *package_owner;
    const NoisyCircuit noisy(circuit, epsilon, package);
    Rng rng(5);
    auto zero = package.makeZeroState(n);
    package.incRef(zero);

    Matrix average(1UL << n, std::vector<std::complex<double>>(1UL << n, 0.0));
    for (int run = 0; run < runs; run++)
    {
        auto state = noisy.run(zero, rng);
        const auto rho = pure_density(state.getVector());
        for (std::size_t i = 0; i < rho.size(); i++)
            for (std::size_t j = 0; j < rho.size(); j++)
                average[i][j] += rho[i][j] / static_cast<double>(runs);
        package.decRef(state);
    }

    const auto rates = IBM_BOSTON.scaled(epsilon);
    const Matrix exact = exact_channel(circuit, [&](const qc::Operation &op) { return rates.of(op); }, zero_density(n));

    double purity = frobenius(exact, exact).real();
    check(purity < 0.9, "the noise is too weak for this test to mean anything");
    for (std::size_t i = 0; i < exact.size(); i++)
        for (std::size_t j = 0; j < exact.size(); j++)
            check(std::abs(average[i][j] - exact[i][j]) <= 5 * std::sqrt(0.25 / runs),
                  "entry (" + std::to_string(i) + ", " + std::to_string(j) + ") of the averaged density matrix");
}

int main()
{
    return run_tests({
        {"every_gate_gets_its_scaled_rate", every_gate_gets_its_scaled_rate},
        {"epsilon_zero_is_the_ideal_circuit", epsilon_zero_is_the_ideal_circuit},
        {"virtual_gates_never_fail", virtual_gates_never_fail},
        {"invalid_noise_is_rejected", invalid_noise_is_rejected},
        {"the_same_seed_gives_the_same_run", the_same_seed_gives_the_same_run},
        {"apply_agrees_with_simulating_the_trajectory", apply_agrees_with_simulating_the_trajectory},
        {"errors_must_be_ordered_by_gate", errors_must_be_ordered_by_gate},
        {"pauli_strings_have_the_depolarising_weights", pauli_strings_have_the_depolarising_weights},
        {"the_average_run_is_the_exact_channel", the_average_run_is_the_exact_channel},
    });
}
