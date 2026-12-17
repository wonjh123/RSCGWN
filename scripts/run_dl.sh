#!/usr/bin/env bash
# Deep-learning experiments for seeds S0..S1 (steps 3-4 of reproduce.sh). Finished runs are skipped,
# so the script can be restarted after an interruption.
# Usage: bash scripts/run_dl.sh [first_seed] [last_seed]      (default 1 20)
set -euo pipefail
S0=${1:-1}; S1=${2:-20}
PY="python"
T="$PY -m src.train.train_dl --skip-existing"
G="pe ae gnole granger te ete"

# 10-minute setting (Tables 3-8, Fig. 3)
for s in $(seq "$S0" "$S1"); do
  $T --model rscgwn --seed "$s"                                         # Table 3, Fig. 3
  $T --model lstm --seed "$s"                                           # Table 3
  for g in $G; do
    $T --model gwn --graph "$g" --seed "$s"                             # Table 3
    $T --model dyngwn --graph "$g" --seed "$s"                          # Table 3
  done
  $T --model rscgwn --graphs rse --seed "$s"                            # Table 4
  $T --model rscgwn --graphs causal --seed "$s"                         # Table 4
  $T --model rscgwn --weighting equal --seed "$s"                       # Table 5
  $T --model rscgwn --fusion representation --weighting equal --seed "$s"   # Table 5
  $T --model rscgwn --fusion representation --seed "$s"                 # Table 5
done

# daily-data setting (Table 9)
for s in $(seq "$S0" "$S1"); do
  $T --freq daily --model rscgwn --seed "$s"
  $T --freq daily --model lstm --seed "$s"
  for g in $G; do
    $T --freq daily --model gwn --graph "$g" --seed "$s"
    $T --freq daily --model dyngwn --graph "$g" --seed "$s"
  done
done
