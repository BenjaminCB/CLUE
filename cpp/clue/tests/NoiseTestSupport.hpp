#ifndef CLUE_NOISE_TEST_SUPPORT_H
#define CLUE_NOISE_TEST_SUPPORT_H

#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "QuantumComputation.hpp"
#include "dd/Package.hpp"
#include "dd/Simulation.hpp"

typedef std::vector<std::vector<std::complex<double>>> Matrix;

inline std::unique_ptr<dd::Package<>> make_package(std::size_t qubits)
{
    return std::make_unique<dd::Package<>>(qubits);
}

inline void check(bool condition, const std::string &what)
{
    if (!condition)
        throw std::runtime_error(what);
}

inline void check_close(double got, double want, double tol, const std::string &what)
{
    if (!(std::abs(got - want) <= tol))
        throw std::runtime_error(what + ": got " + std::to_string(got) + ", expected " + std::to_string(want) + " (tolerance " + std::to_string(tol) + ")");
}

/* Runs `body` and requires it to throw `E`. */
template <typename E>
inline void check_throws(const std::function<void()> &body, const std::string &what)
{
    try
    {
        body();
    }
    catch (const E &)
    {
        return;
    }
    throw std::runtime_error("Expected exception was not thrown: " + what);
}

inline Matrix unitary(const qc::QuantumComputation &circuit)
{
    const std::size_t n = circuit.getNqubits();
    const std::size_t N = 1UL << n;
    auto package_owner = make_package(n);
    dd::Package<> &package = *package_owner;
    Matrix result(N, std::vector<std::complex<double>>(N, 0.0));
    for (std::size_t column = 0; column < N; column++)
    {
        std::vector<bool> bits(n);
        for (std::size_t q = 0; q < n; q++)
            bits[q] = (column >> q) & 1UL;
        auto out = dd::simulate(&circuit, package.makeBasisState(n, bits), package);
        const auto amplitudes = out.getVector();
        for (std::size_t row = 0; row < N; row++)
            result[row][column] = amplitudes[row];
        package.decRef(out);
        package.garbageCollect();
    }
    return result;
}

inline Matrix identity(std::size_t dim)
{
    Matrix result(dim, std::vector<std::complex<double>>(dim, 0.0));
    for (std::size_t i = 0; i < dim; i++)
        result[i][i] = 1.0;
    return result;
}

inline Matrix multiply(const Matrix &A, const Matrix &B)
{
    Matrix result(A.size(), std::vector<std::complex<double>>(B[0].size(), 0.0));
    for (std::size_t i = 0; i < A.size(); i++)
        for (std::size_t k = 0; k < B.size(); k++)
            for (std::size_t j = 0; j < B[0].size(); j++)
                result[i][j] += A[i][k] * B[k][j];
    return result;
}

inline Matrix dagger(const Matrix &A)
{
    Matrix result(A[0].size(), std::vector<std::complex<double>>(A.size(), 0.0));
    for (std::size_t i = 0; i < A.size(); i++)
        for (std::size_t j = 0; j < A[0].size(); j++)
            result[j][i] = std::conj(A[i][j]);
    return result;
}

/* tr(A^dagger B), the Frobenius inner product of the draft. */
inline std::complex<double> frobenius(const Matrix &A, const Matrix &B)
{
    std::complex<double> result = 0.0;
    for (std::size_t i = 0; i < A.size(); i++)
        for (std::size_t j = 0; j < A[0].size(); j++)
            result += std::conj(A[i][j]) * B[i][j];
    return result;
}

inline void check_same_up_to_phase(const Matrix &got, const Matrix &want, const std::string &what, double tol = 1e-9)
{
    check(got.size() == want.size(), what + ": the dimensions differ");
    std::size_t pi = 0, pj = 0;
    for (std::size_t i = 0; i < want.size(); i++)
        for (std::size_t j = 0; j < want[i].size(); j++)
            if (std::abs(want[i][j]) > std::abs(want[pi][pj]))
            {
                pi = i;
                pj = j;
            }
    const std::complex<double> phase = got[pi][pj] / want[pi][pj];
    check(std::abs(std::abs(phase) - 1.0) <= tol, what + ": the pivot entries differ in modulus");
    for (std::size_t i = 0; i < want.size(); i++)
        for (std::size_t j = 0; j < want[i].size(); j++)
            check(std::abs(got[i][j] - phase * want[i][j]) <= tol,
                  what + ": entry (" + std::to_string(i) + ", " + std::to_string(j) + ") differs");
}

inline Matrix operation_matrix(const qc::Operation &op, std::size_t n)
{
    qc::QuantumComputation single(n);
    single.emplace_back(op.clone());
    return unitary(single);
}

/* |0...0><0...0| on `n` qubits. */
inline Matrix zero_density(std::size_t n)
{
    Matrix rho(1UL << n, std::vector<std::complex<double>>(1UL << n, 0.0));
    rho[0][0] = 1.0;
    return rho;
}

/* |v><v| for a state vector `v`. */
inline Matrix pure_density(const std::vector<std::complex<double>> &v)
{
    Matrix rho(v.size(), std::vector<std::complex<double>>(v.size(), 0.0));
    for (std::size_t i = 0; i < v.size(); i++)
        for (std::size_t j = 0; j < v.size(); j++)
            rho[i][j] = v[i] * std::conj(v[j]);
    return rho;
}

inline Matrix exact_channel(const qc::QuantumComputation &circuit, const std::function<double(const qc::Operation &)> &rate, Matrix rho)
{
    const std::size_t n = circuit.getNqubits();
    for (const auto &op : circuit)
    {
        const Matrix U = operation_matrix(*op, n);
        rho = multiply(multiply(U, rho), dagger(U));

        const double lambda = rate(*op);
        if (lambda == 0.0)
            continue;

        const auto used = op->getUsedQubits();
        const std::vector<qc::Qubit> qubits(used.begin(), used.end());
        const std::size_t strings = 1UL << (2 * qubits.size());
        Matrix twirled(rho.size(), std::vector<std::complex<double>>(rho.size(), 0.0));
        for (std::size_t s = 0; s < strings; s++)
        {
            qc::QuantumComputation pauli(n);
            for (std::size_t position = 0; position < qubits.size(); position++)
            {
                switch ((s >> (2 * position)) & 3UL)
                {
                case 1:
                    pauli.x(qubits[position]);
                    break;
                case 2:
                    pauli.y(qubits[position]);
                    break;
                case 3:
                    pauli.z(qubits[position]);
                    break;
                default:
                    break;
                }
            }
            const Matrix P = unitary(pauli);
            const Matrix term = multiply(multiply(P, rho), dagger(P));
            for (std::size_t i = 0; i < rho.size(); i++)
                for (std::size_t j = 0; j < rho.size(); j++)
                    twirled[i][j] += term[i][j];
        }
        for (std::size_t i = 0; i < rho.size(); i++)
            for (std::size_t j = 0; j < rho.size(); j++)
                rho[i][j] = (1.0 - lambda) * rho[i][j] + lambda / static_cast<double>(strings) * twirled[i][j];
    }
    return rho;
}

inline int run_tests(const std::vector<std::pair<std::string, std::function<void()>>> &tests)
{
    for (const auto &test : tests)
    {
        try
        {
            test.second();
        }
        catch (const std::exception &e)
        {
            std::cerr << "FAILED " << test.first << ": " << e.what() << std::endl;
            return 1;
        }
        std::cout << "ok " << test.first << std::endl;
    }
    return 0;
}

#endif
