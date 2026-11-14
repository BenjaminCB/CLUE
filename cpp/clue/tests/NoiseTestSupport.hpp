#ifndef CLUE_NOISE_TEST_SUPPORT_H
#define CLUE_NOISE_TEST_SUPPORT_H

#include <cmath>
#include <complex>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "QuantumComputation.hpp"
#include "dd/FunctionalityConstruction.hpp"
#include "dd/Package.hpp"

typedef std::vector<std::vector<std::complex<double>>> Matrix;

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
    dd::Package<> package(n);
    auto functionality = dd::buildFunctionality(&circuit, package);
    return functionality.getMatrix(n);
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
