default:
    @just --list

# Configure and build the C++ library, the apps and the test binaries
# into cpp/clue/build -- where tests/quantum/table1_cpp.sh and table2_cpp.sh look
# for them.
build:
    cmake -S cpp/clue -B cpp/clue/build -G Ninja
    cmake --build cpp/clue/build

# Run the C++ test binaries through ctest. Needs `just build` first.
cpp-test *args:
    ctest --test-dir cpp/clue/build --output-on-failure {{ args }}

# Run one of the C++ apps by its short name, e.g.
# `just app main_script search -m 5 -M 5 -r 1 -t CLUE` or `just app main_noise_script`.
# Needs `just build` first. Runs from the build dir on purpose: the apps resolve
# their data paths relative to the CWD (main_noise_script.cpp:90 appends to
# ../../../../tests/quantum/noise_results/), which is the same convention
# tests/quantum/table{1,2}_cpp.sh follow. From the repo root the CSV path would
# escape the repo and ofstream would drop every row without an error.
app name *args:
    cd cpp/clue/build/apps && ./CLUE_{{ name }} {{ args }}

# Run the tests of the stochastic noise simulation (cpp/clue/tests/Noise_*_Tests.cpp).
stochastic-test *args:
    ctest --test-dir cpp/clue/build --output-on-failure -R '^Noise_' {{ args }}

# Stress test the noisy bisimulation on Grover by stochastic simulation on decision diagrams.
stress-grover *args:
    cpp/clue/build/apps/CLUE_main_stochastic stress-grover {{ args }}

# Stress test the noisy bisimulation on the MaxCut cost layer by stochastic simulation.
stress-qaoa-maxcut *args:
    cpp/clue/build/apps/CLUE_main_stochastic stress-qaoa-maxcut {{ args }}

# Sweep the error-rate scaling epsilon for noisy Grover at a fixed register size.
sweep-grover *args:
    cpp/clue/build/apps/CLUE_main_stochastic sweep-grover {{ args }}

# Sweep the error-rate scaling epsilon for the noisy MaxCut cost layer at a fixed graph size.
sweep-qaoa-maxcut *args:
    cpp/clue/build/apps/CLUE_main_stochastic sweep-qaoa-maxcut {{ args }}

# The Python correctness pass over every experiment type in tests/quantum, at the
# smallest sizes.
quantum-test:
    cd tests/quantum && sh test.sh

# A full data table of the paper in Python: `just table 1` or `just table 2`.
# Hours of compute; the C++ equivalents below are the fast path.
table n:
    cd tests/quantum && sh table{{ n }}.sh

# The same table from the C++ apps: `just table-cpp 1`. Needs `just build` first.
table-cpp n:
    cd tests/quantum && sh table{{ n }}_cpp.sh

# Collect the [result]*.csv files in tests/quantum into the paper's tables.
print-table *args:
    cd tests/quantum && python3 print_table.py {{ args }}

# The ODE lumping examples: `just example list` to see the names, then
# `just example BIOMD0000000504`.
example *args:
    cd tests/examples && python3 clue_example.py {{ args }}

# The numerical (approximate) lumping examples, same shape as `just example`.
numerical *args:
    cd tests/numerical && python3 numerical_example.py {{ args }}

# Open notebooks/*.ipynb and Tutorial.ipynb in JupyterLab.
lab *args:
    jupyter lab {{ args }}

# Re-resolve nix/requirements.in into the pinned nix/requirements.txt. The date cut
# keeps the whole tree in the 2023 era that this code was written against; re-enter
# the dev shell afterwards and it reinstalls ./.venv from the new lock.
relock:
    uv pip compile nix/requirements.in -o nix/requirements.txt --python-version 3.11 --exclude-newer 2023-11-01T00:00:00Z
