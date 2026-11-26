#!/bin/sh
# Stochastic stress tests and error-rate sweeps behind stochastic.ipynb.
# Run from the repo root after `just build`.
set -e
out=tests/quantum/noise_results/stochastic-2026-11-26
app=cpp/clue/build/apps/CLUE_main_stochastic
rm -f $out/stress-*.csv

for eps in 1 10; do
    $app stress-grover --min-qubits 2 --max-qubits 5 --repeats 2 --epsilon $eps --max-seconds 300 \
        --csv $out/stress-grover.csv | tee $out/stress-grover-eps$eps.log
    $app stress-qaoa-maxcut --min-vertices 2 --max-vertices 6 --repeats 3 --max-dim 16 --epsilon $eps --max-seconds 300 \
        --csv $out/stress-maxcut.csv | tee $out/stress-maxcut-eps$eps.log
done

for q in 2 3 4; do
    $app sweep-grover --qubits $q --csv $out/sweep-grover-q$q.csv | tee $out/sweep-grover-q$q.log
done
for q in 2 3 4 5; do
    $app sweep-qaoa-maxcut --qubits $q --max-dim 16 --csv $out/sweep-maxcut-q$q.csv | tee $out/sweep-maxcut-q$q.log
done
