#!/usr/bin/env bash
# Reproduce everything. run_pilot.py is resumable: it stops after the given time budget (seconds),
# so repeat the first command until it prints "ALL DONE".
set -e
cd "$(dirname "$0")"
python scripts/run_pilot.py 250        # 143 runs -> results/raw/results.jsonl   (repeat until ALL DONE)
python scripts/analyze.py              # -> results/processed/summary.csv (+ console tables)
python scripts/plot_results.py         # -> results/plots/fig_results_*.png
