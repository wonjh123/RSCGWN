#!/usr/bin/env bash
# Reproduce every experiment of the paper, then rebuild the tables and figures.
# Usage: bash scripts/reproduce.sh [first_seed] [last_seed]      (default 1 20, as in the paper)
# GPU time (RTX 5070 Ti, measured): ~85 min per graph model per seed (25 folds x 50 epochs),
# ~150 min for representation-level fusion, ~30 min for LSTM -> roughly 30 GPU-hours per seed in total.
set -euo pipefail
S0=${1:-1}; S1=${2:-20}
PY="python"

# 1) data (downloaded files are untrusted: run the downloader isolated, paths as arguments)
$PY -I src/data/download_binance.py --out data/raw --start 2023-05 --end 2025-06
$PY -m src.data.build_panel
$PY -m src.graphs.build_graphs                    # 10-min graphs
$PY -m src.graphs.build_graphs --freq daily       # daily graphs (Sec. 5.6)
$PY -m src.eval.cojump                            # co-jump intensity (Sec. 4.4)

# 2) statistical baselines (deterministic, single run)
$PY -m src.train.run_baselines
$PY -m src.train.run_baselines --setting daily

# 3) deep-learning models, 20 seeds (10-minute and daily settings; resumable)
bash scripts/run_dl.sh "$S0" "$S1"

# 4) tables and figures
$PY -m src.eval.make_tables
