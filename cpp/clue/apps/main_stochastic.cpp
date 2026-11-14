#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/resource.h>

#include "noise/Basis.hpp"
#include "noise/Circuits.hpp"
#include "noise/Reduction.hpp"

using namespace std;
using namespace noise;

const string NOISE_MODEL = "depolarizing-per-gate-ibm-boston-rates-stochastic";
const string RESULTS_DIR = "tests/quantum/noise_results";

/* Command line */
class Arguments
{
private:
    map<string, string> values;
    set<string> used;

public:
    Arguments(int argc, char **argv, int first)
    {
        for (int i = first; i < argc; i += 2)
        {
            const string key = argv[i];
            if (key.rfind("--", 0) != 0)
                throw invalid_argument("Expected an option, found '" + key + "'");
            if (i + 1 >= argc)
                throw invalid_argument("Option " + key + " needs a value");
            this->values[key.substr(2)] = argv[i + 1];
        }
    }

    bool has(const string &key)
    {
        this->used.insert(key);
        return this->values.count(key) > 0;
    }
    string text(const string &key, const string &fallback)
    {
        return this->has(key) ? this->values[key] : fallback;
    }
    double real(const string &key, double fallback)
    {
        return this->has(key) ? stod(this->values[key]) : fallback;
    }
    size_t count(const string &key, size_t fallback)
    {
        return this->has(key) ? stoul(this->values[key]) : fallback;
    }
    void reject_unknown()
    {
        for (const auto &entry : this->values)
            if (!this->used.count(entry.first))
                throw invalid_argument("Unknown option --" + entry.first);
    }
};

ReductionOptions reduction_options(Arguments &args)
{
    ReductionOptions options;
    options.epsilon = args.real("epsilon", options.epsilon);
    options.accuracy = args.real("accuracy", options.accuracy);
    options.confidence = args.real("confidence", options.confidence);
    options.samples = args.count("samples", options.samples);
    options.delta = args.real("delta", options.delta);
    options.max_dim = args.count("max-dim", options.max_dim);
    options.seed = args.count("seed", options.seed);
    options.threads = args.count("threads", options.threads);
    return options;
}

/* CSV output */
string csv_line(const vector<string> &cells)
{
    stringstream line;
    for (size_t i = 0; i < cells.size(); i++)
    {
        const bool quote = cells[i].find_first_of(",\"") != string::npos;
        line << (i ? "," : "") << (quote ? "\"" : "") << cells[i] << (quote ? "\"" : "");
    }
    return line.str();
}

void append_row(const string &path, const vector<string> &header, const vector<string> &row)
{
    const filesystem::path file(path);
    if (file.has_parent_path())
        filesystem::create_directories(file.parent_path());

    const bool is_new = !filesystem::exists(file);
    if (!is_new)
    {
        ifstream in(file);
        string existing;
        getline(in, existing);
        if (!existing.empty() && existing != csv_line(header))
            throw runtime_error(path + " already has a different header. Append this run to a different file.");
    }
    ofstream out(file, ios::app);
    if (!out)
        throw runtime_error("Cannot write to " + path);
    if (is_new)
        out << csv_line(header) << "\n";
    out << csv_line(row) << "\n";
}

template <typename T>
string cell(const T &value)
{
    stringstream stream;
    stream << setprecision(17) << value;
    return stream.str();
}

double peak_rss_mb()
{
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<double>(usage.ru_maxrss) / 1024.0;
}

string edges_to_string(const maxcut::Edges &edges)
{
    stringstream stream;
    stream << "[";
    for (size_t i = 0; i < edges.size(); i++)
        stream << (i ? ", " : "") << "(" << edges[i].first << ", " << edges[i].second << ")";
    stream << "]";
    return stream.str();
}

const vector<string> ESTIMATOR_HEADER = {"closed", "samples", "max_dim", "accuracy", "confidence", "seed", "purity",
                                         "clean_run_probability", "check_power", "overlap_estimated", "overlap_reduced"};

vector<string> estimator_cells(const ReductionResult &result, const ReductionOptions &options)
{
    return {cell(result.closed), cell(result.samples), cell(options.max_dim), cell(options.accuracy), cell(options.confidence),
            cell(options.seed), cell(result.purity), cell(result.clean_probability), cell(result.check_power),
            cell(result.overlap_estimated), cell(result.overlap_reduced)};
}

vector<string> concat(vector<string> left, const vector<string> &right)
{
    left.insert(left.end(), right.begin(), right.end());
    return left;
}

string dimension_text(const ReductionResult &result)
{
    return string(result.closed ? "" : ">=") + to_string(result.reduced_dim);
}

void print_settings(const ReductionOptions &options, bool with_epsilon)
{
    const size_t samples = sample_count(options);
    const double delta = options.delta >= 0 ? options.delta : sqrt(options.accuracy);
    cout << "estimate: " << samples << " samples (pairs of runs)";
    if (options.samples == 0)
        cout << " for accuracy " << options.accuracy << " at confidence " << options.confidence << " over the "
             << gram_observations(options.max_dim) << " scalar products";
    cout << ", powers 0.." << options.max_dim << ", seed " << options.seed << endl;
    cout << "reduction: a residual is a new direction when eta^2 > delta^2 = " << delta * delta << " (delta=" << delta << ")" << endl;
    if (with_epsilon)
    {
        const ErrorRates rates = options.rates.scaled(options.epsilon);
        cout << "epsilon=" << options.epsilon << "  simulated error rates: cz=" << rates.cz << "  sx=" << rates.sx
             << "  x=" << rates.x << "  rz=" << rates.rz << endl;
    }
}

/* Grover */
ReductionResult run_grover(size_t n, const ReductionOptions &options)
{
    const size_t target = (1UL << n) - 1;
    return run_reduction(grover::prep_circuit(n), grover::iteration_circuit(n, target), target, options);
}

int stress_grover(Arguments &args)
{
    const size_t min_qubits = args.count("min-qubits", 2), max_qubits = args.count("max-qubits", 6), repeats = args.count("repeats", 1);
    const double max_seconds = args.real("max-seconds", 30.0);
    const string csv = args.text("csv", "");
    ReductionOptions options = reduction_options(args);
    args.reject_unknown();

    const vector<string> header = concat({"qubits", "state_dim", "iterations", "target", "epsilon", "delta", "time_lumping", "peak_rss_mb",
                                          "ambient_dim", "reduced_dim", "red_ratio", "gate", "noise_model", "error_cz", "error_sx", "error_x",
                                          "gate_count", "prep_gate_count"},
                                         ESTIMATOR_HEADER);

    cout << "Stress test: noisy quantum bisimulation on Grover's algorithm, by stochastic simulation on decision diagrams" << endl;
    cout << "noise: depolarizing, per gate, IBM Heron basis {CZ, RZ, SX, X}, ibm_boston error rates" << endl;
    cout << "structure: noisy preparation once from |0...0>, then the oracle/diffuser loop is iterated" << endl;
    print_settings(options, true);
    cout << setw(6) << "qubits" << setw(10) << "|states>" << setw(7) << "iters" << setw(9) << "A gates" << setw(11) << "time (s)"
         << setw(9) << "lumped" << setw(10) << "ambient" << setw(9) << "ratio" << setw(11) << "factor" << setw(11) << "<w|A^K|w>"
         << setw(10) << "reduced" << endl;

    const ErrorRates rates = options.rates.scaled(options.epsilon);
    const uint64_t first_seed = options.seed;
    for (size_t n = min_qubits; n <= max_qubits; n++)
    {
        double slowest = 0.0;
        for (size_t repeat = 0; repeat < repeats; repeat++)
        {
            options.seed = first_seed + repeat;
            const ReductionResult result = run_grover(n, options);
            const size_t target = (1UL << n) - 1;
            const double ratio = static_cast<double>(result.reduced_dim) / static_cast<double>(result.ambient_dim);
            slowest = max(slowest, result.seconds);

            cout << setw(6) << n << setw(10) << (1UL << n) << setw(7) << grover::optimal_iterations(n) << setw(9) << result.gate_count
                 << setw(11) << fixed << setprecision(4) << result.seconds << setw(9) << dimension_text(result) << setw(10) << result.ambient_dim
                 << setw(9) << setprecision(5) << ratio << setw(10) << setprecision(1) << 1 / ratio << "x" << setw(11) << setprecision(4)
                 << result.overlap_estimated << setw(10) << result.overlap_reduced << defaultfloat << setprecision(6) << endl;

            if (!csv.empty())
                append_row(csv, header,
                           concat({cell(n), cell(1UL << n), cell(grover::optimal_iterations(n)), cell(target), cell(options.epsilon),
                                   cell(result.delta), cell(result.seconds), cell(peak_rss_mb()), cell(result.ambient_dim),
                                   cell(result.reduced_dim), cell(ratio), "target=" + to_string(target), NOISE_MODEL, cell(rates.cz),
                                   cell(rates.sx), cell(rates.x), cell(result.gate_count), cell(result.prep_gate_count)},
                                  estimator_cells(result, options)));
        }
        if (slowest > max_seconds)
        {
            cout << "-- stopping: size n=" << n << " took " << slowest << "s, over the " << max_seconds << "s budget --" << endl;
            break;
        }
    }
    return 0;
}

int sweep_grover(Arguments &args)
{
    const size_t qubits = args.count("qubits", 2), points = args.count("points", 25);
    const double eps_min = args.real("eps-min", 1e-5);
    const string csv = args.text("csv", RESULTS_DIR + "/sweep-grover-q" + to_string(qubits) + ".csv");
    ReductionOptions options = reduction_options(args);
    if (args.has("epsilon"))
        throw invalid_argument("A sweep varies epsilon itself; use --eps-min and --points");
    args.reject_unknown();

    const vector<string> header = concat({"qubits", "epsilon", "lambda_cz", "lambda_sx", "lambda_x", "ambient_dim", "reduced_dim",
                                          "lumping_factor", "red_ratio", "time_lumping", "peak_rss_mb", "delta", "target", "iterations",
                                          "gate_count", "prep_gate_count", "noise_model"},
                                         ESTIMATOR_HEADER);
    filesystem::remove(csv); // one row per epsilon; the file is rewritten on every run

    cout << "Error-rate sweep: noisy Grover, " << qubits << " qubits, by stochastic simulation -> " << csv << endl;
    print_settings(options, false);
    cout << setw(12) << "epsilon" << setw(13) << "lambda_cz" << setw(9) << "lumped" << setw(9) << "ambient" << setw(10) << "factor"
         << setw(11) << "time (s)" << setw(9) << "purity" << setw(11) << "<w|A^K|w>" << setw(10) << "reduced" << endl;

    const size_t target = (1UL << qubits) - 1;
    for (double epsilon : epsilon_grid(points, eps_min, -1.0, options.rates))
    {
        options.epsilon = epsilon;
        const ReductionResult result = run_grover(qubits, options);
        const ErrorRates rates = options.rates.scaled(epsilon);
        const double factor = static_cast<double>(result.ambient_dim) / static_cast<double>(result.reduced_dim);

        cout << setw(12) << setprecision(4) << epsilon << setw(13) << rates.cz << setw(9) << dimension_text(result) << setw(9)
             << result.ambient_dim << setw(9) << fixed << setprecision(2) << factor << "x" << setw(11) << setprecision(4) << result.seconds
             << setw(9) << result.purity << setw(11) << result.overlap_estimated << setw(10) << result.overlap_reduced << defaultfloat
             << setprecision(6) << endl;

        append_row(csv, header,
                   concat({cell(qubits), cell(epsilon), cell(rates.cz), cell(rates.sx), cell(rates.x), cell(result.ambient_dim),
                           cell(result.reduced_dim), cell(factor), cell(1 / factor), cell(result.seconds), cell(peak_rss_mb()),
                           cell(result.delta), cell(target), cell(grover::optimal_iterations(qubits)), cell(result.gate_count),
                           cell(result.prep_gate_count), NOISE_MODEL},
                          estimator_cells(result, options)));
    }
    return 0;
}

/* MaxCut cost layer */
ReductionResult run_maxcut(size_t n, const maxcut::Edges &edges, double gamma, const ReductionOptions &options)
{
    return run_reduction(maxcut::prep_circuit(n), maxcut::cost_circuit(n, edges, gamma), 0, options);
}

int stress_maxcut(Arguments &args)
{
    const size_t min_vertices = args.count("min-vertices", 2), max_vertices = args.count("max-vertices", 4), repeats = args.count("repeats", 1);
    const double density = args.real("density", 1.0), gamma = args.real("gamma", 1.0), max_seconds = args.real("max-seconds", 30.0);
    const uint64_t graph_seed = args.count("graph-seed", 42);
    const string csv = args.text("csv", "");
    ReductionOptions options = reduction_options(args);
    args.reject_unknown();

    const vector<string> header = concat({"vertices", "state_dim", "edges", "gamma", "epsilon", "delta", "time_lumping", "peak_rss_mb",
                                          "ambient_dim", "reduced_dim", "red_ratio", "graph", "noise_model", "error_cz", "error_sx",
                                          "error_x", "gate_count", "prep_gate_count", "predicted_noisefree_dim"},
                                         ESTIMATOR_HEADER);

    cout << "Stress test: noisy quantum bisimulation on the MaxCut cost layer, by stochastic simulation on decision diagrams" << endl;
    cout << "noise: depolarizing, per gate, IBM Heron basis {CZ, RZ, SX, X}, ibm_boston error rates" << endl;
    cout << "structure: noisy preparation once from |0...0>, then exp(-i*gamma*cut) is iterated (no QAOA mixer)" << endl;
    cout << "predicted: distinct cut differences |{c_i - c_j}| in density space, against the distinct cut values |{c_i}| in state space" << endl;
    cout << "density=" << density << "  gamma=" << gamma << "  graph-seed=" << graph_seed << endl;
    print_settings(options, true);
    cout << setw(8) << "vertices" << setw(10) << "|states>" << setw(7) << "edges" << setw(8) << "A gates" << setw(11) << "time (s)"
         << setw(9) << "lumped" << setw(9) << "predict" << setw(6) << "cuts" << setw(10) << "ambient" << setw(11) << "factor" << endl;

    const ErrorRates rates = options.rates.scaled(options.epsilon);
    const uint64_t first_seed = options.seed;
    for (size_t n = min_vertices; n <= max_vertices; n++)
    {
        const maxcut::Edges edges = maxcut::random_graph(n, density, graph_seed);
        const size_t predicted = maxcut::cut_difference_count(n, edges);
        double slowest = 0.0;
        for (size_t repeat = 0; repeat < repeats; repeat++)
        {
            options.seed = first_seed + repeat;
            const ReductionResult result = run_maxcut(n, edges, gamma, options);
            const double ratio = static_cast<double>(result.reduced_dim) / static_cast<double>(result.ambient_dim);
            slowest = max(slowest, result.seconds);

            cout << setw(8) << n << setw(10) << (1UL << n) << setw(7) << edges.size() << setw(8) << result.gate_count << setw(11) << fixed
                 << setprecision(4) << result.seconds << setw(9) << dimension_text(result) << setw(9) << predicted << setw(6)
                 << maxcut::cut_values(n, edges).size() << setw(10) << result.ambient_dim << setw(10) << setprecision(1) << 1 / ratio << "x"
                 << defaultfloat << setprecision(6) << endl;

            if (!csv.empty())
                append_row(csv, header,
                           concat({cell(n), cell(1UL << n), cell(edges.size()), cell(gamma), cell(options.epsilon), cell(result.delta),
                                   cell(result.seconds), cell(peak_rss_mb()), cell(result.ambient_dim), cell(result.reduced_dim), cell(ratio),
                                   edges_to_string(edges), NOISE_MODEL, cell(rates.cz), cell(rates.sx), cell(rates.x),
                                   cell(result.gate_count), cell(result.prep_gate_count), cell(predicted)},
                                  estimator_cells(result, options)));
        }
        if (slowest > max_seconds)
        {
            cout << "-- stopping: size n=" << n << " took " << slowest << "s, over the " << max_seconds << "s budget --" << endl;
            break;
        }
    }
    return 0;
}

int sweep_maxcut(Arguments &args)
{
    const size_t qubits = args.count("qubits", 2), points = args.count("points", 25);
    const double eps_min = args.real("eps-min", 1e-5), density = args.real("density", 1.0), gamma = args.real("gamma", 1.0);
    const uint64_t graph_seed = args.count("graph-seed", 42);
    const string csv = args.text("csv", RESULTS_DIR + "/sweep-maxcut-q" + to_string(qubits) + ".csv");
    ReductionOptions options = reduction_options(args);
    if (args.has("epsilon"))
        throw invalid_argument("A sweep varies epsilon itself; use --eps-min and --points");
    args.reject_unknown();

    const vector<string> header = concat({"vertices", "epsilon", "lambda_cz", "lambda_sx", "lambda_x", "ambient_dim", "reduced_dim",
                                          "lumping_factor", "red_ratio", "predicted_noisefree_dim", "time_lumping", "peak_rss_mb", "delta",
                                          "edges", "gamma", "graph", "gate_count", "prep_gate_count", "noise_model"},
                                         ESTIMATOR_HEADER);
    filesystem::remove(csv);

    const maxcut::Edges edges = maxcut::random_graph(qubits, density, graph_seed);
    const size_t predicted = maxcut::cut_difference_count(qubits, edges);

    cout << "Error-rate sweep: noisy MaxCut cost layer, " << qubits << " vertices, density=" << density << ", gamma=" << gamma
         << ", by stochastic simulation -> " << csv << endl;
    print_settings(options, false);
    cout << setw(12) << "epsilon" << setw(13) << "lambda_cz" << setw(9) << "lumped" << setw(9) << "predict" << setw(9) << "ambient"
         << setw(10) << "factor" << setw(11) << "time (s)" << setw(9) << "purity" << endl;

    for (double epsilon : epsilon_grid(points, eps_min, -1.0, options.rates))
    {
        options.epsilon = epsilon;
        const ReductionResult result = run_maxcut(qubits, edges, gamma, options);
        const ErrorRates rates = options.rates.scaled(epsilon);
        const double factor = static_cast<double>(result.ambient_dim) / static_cast<double>(result.reduced_dim);

        cout << setw(12) << setprecision(4) << epsilon << setw(13) << rates.cz << setw(9) << dimension_text(result) << setw(9) << predicted
             << setw(9) << result.ambient_dim << setw(9) << fixed << setprecision(2) << factor << "x" << setw(11) << setprecision(4)
             << result.seconds << setw(9) << result.purity << defaultfloat << setprecision(6) << endl;

        append_row(csv, header,
                   concat({cell(qubits), cell(epsilon), cell(rates.cz), cell(rates.sx), cell(rates.x), cell(result.ambient_dim),
                           cell(result.reduced_dim), cell(factor), cell(1 / factor), cell(predicted), cell(result.seconds),
                           cell(peak_rss_mb()), cell(result.delta), cell(edges.size()), cell(gamma), edges_to_string(edges),
                           cell(result.gate_count), cell(result.prep_gate_count), NOISE_MODEL},
                          estimator_cells(result, options)));
    }
    return 0;
}

int main(int argc, char **argv)
{
    const string usage = "usage: CLUE_main_stochastic {stress-grover|stress-qaoa-maxcut|sweep-grover|sweep-qaoa-maxcut} [--option value ...]\n"
                         "       the options are listed at the top of cpp/clue/apps/main_stochastic.cpp";
    if (argc < 2)
    {
        cerr << usage << endl;
        return 2;
    }

    try
    {
        const string command = argv[1];
        Arguments args(argc, argv, 2);
        if (command == "stress-grover")
            return stress_grover(args);
        if (command == "stress-qaoa-maxcut")
            return stress_maxcut(args);
        if (command == "sweep-grover")
            return sweep_grover(args);
        if (command == "sweep-qaoa-maxcut")
            return sweep_maxcut(args);
        cerr << "Unknown command '" << command << "'\n"
             << usage << endl;
        return 2;
    }
    catch (const exception &e)
    {
        cerr << "error: " << e.what() << endl;
        return 1;
    }
}
